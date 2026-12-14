//! Model-agnostic multi-state cache manager and radix prefix tree.

use std::collections::{BTreeSet, HashMap, HashSet};

use finfer_core::ids::{SlotHandle, StateId};
use finfer_core::state::{PrefixReusePolicy, RestorePlan, StateKind, StateSpec, StorageSpec};

pub use crate::scheduler::{
    CacheError, CachePort, PageDelta, StateOp, StepCachePlan, StepReserveItem,
};

/// State operation code: zero-initialize a fixed-slot state for a cold request.
pub const STATE_OP_RESET: u32 = 1;
/// State operation code: restore a fixed-slot state from a checkpoint slot.
pub const STATE_OP_RESTORE_CKPT: u32 = 2;
/// State operation code: snapshot a fixed-slot state into a checkpoint slot.
pub const STATE_OP_SAVE_CKPT: u32 = 3;
/// State operation code: bind a physical fixed-slot index to a request slot before restoring a checkpoint.
pub const STATE_OP_BIND_SLOT: u32 = 4;

/// Base metadata cost unit per restored checkpoint operation in reuse-cost estimation.
const CKPT_RESTORE_COST_UNITS: u64 = 32;

const ROOT_NODE_ID: usize = 0;

/// Packs `(state_id, slot_or_ckpt_index)` into a `StateOp::arg` word.
#[must_use]
pub const fn pack_state_op_arg(state_id: StateId, index: u32) -> u32 {
    ((state_id.0 as u32) << 16) | (index & 0xFFFF)
}

/// Unpacks `(state_id, slot_or_ckpt_index)` from a `StateOp::arg` word.
#[must_use]
pub const fn unpack_state_op_arg(arg: u32) -> (StateId, u16) {
    (StateId((arg >> 16) as u16), (arg & 0xFFFF) as u16)
}

/// Per-state capacity demand passed to [`CacheManager::can_reserve_all`] and [`CacheManager::try_reserve_all`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateDemand {
    pub state_id: StateId,
    pub additional_pages: u32,
    pub needs_slot: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StateReserved {
    Paged { state_idx: usize, pages: Vec<u32> },
    FixedSlot { state_idx: usize, slot: Option<u32> },
}

/// Receipt returned by [`CacheManager::try_reserve_all`] and consumed by [`CacheManager::commit_reservation`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReservationReceipt {
    handle: SlotHandle,
    reserved: Vec<StateReserved>,
}

impl ReservationReceipt {
    /// Returns the request handle associated with this reservation.
    #[must_use]
    pub const fn handle(&self) -> SlotHandle {
        self.handle
    }
}

#[derive(Debug)]
struct PagedPool {
    spec: StateSpec,
    page_size: u32,
    num_pages: u32,
    free_pages: Vec<u32>,
    refcounts: Vec<u32>,
    in_radix: Vec<bool>,
    evictable_count: u32,
}

impl PagedPool {
    fn new(spec: StateSpec, page_size: u32, num_pages: u32) -> Self {
        Self {
            spec,
            page_size,
            num_pages,
            free_pages: (0..num_pages).rev().collect(),
            refcounts: vec![0; num_pages as usize],
            in_radix: vec![false; num_pages as usize],
            evictable_count: 0,
        }
    }

    fn available_pages(&self) -> u32 {
        (self.free_pages.len() as u32).saturating_add(self.evictable_count)
    }

    fn active_pages(&self) -> u32 {
        self.num_pages.saturating_sub(self.available_pages())
    }

    fn inc_ref(&mut self, phys: u32) {
        let idx = phys as usize;
        if self.refcounts[idx] == 0 && self.in_radix[idx] {
            self.evictable_count = self.evictable_count.saturating_sub(1);
        }
        self.refcounts[idx] += 1;
    }

    fn dec_ref(&mut self, phys: u32) {
        let idx = phys as usize;
        debug_assert!(self.refcounts[idx] > 0);
        self.refcounts[idx] -= 1;
        if self.refcounts[idx] == 0 {
            if self.in_radix[idx] {
                self.evictable_count += 1;
            } else {
                self.free_pages.push(phys);
            }
        }
    }

    fn set_in_radix(&mut self, phys: u32, present: bool) {
        let idx = phys as usize;
        let old = self.in_radix[idx];
        if old == present {
            return;
        }
        self.in_radix[idx] = present;
        if self.refcounts[idx] == 0 {
            if present {
                self.evictable_count += 1;
            } else {
                self.evictable_count = self.evictable_count.saturating_sub(1);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CkptSlotMeta {
    node_id: usize,
    pin_count: u32,
    last_used_tick: u64,
}

#[derive(Debug)]
struct FixedSlotPool {
    spec: StateSpec,
    num_slots: u32,
    ckpt_slots: u32,
    free_slots: Vec<u32>,
    slot_owners: Vec<Option<SlotHandle>>,
    free_ckpt_slots: Vec<u32>,
    ckpt_meta: Vec<Option<CkptSlotMeta>>,
    unpinned_ckpts: BTreeSet<(u64, u32)>,
}

impl FixedSlotPool {
    fn new(spec: StateSpec, num_slots: u32, ckpt_slots: u32) -> Self {
        Self {
            spec,
            num_slots,
            ckpt_slots,
            free_slots: (0..num_slots).rev().collect(),
            slot_owners: vec![None; num_slots as usize],
            free_ckpt_slots: (0..ckpt_slots).rev().collect(),
            ckpt_meta: vec![None; ckpt_slots as usize],
            unpinned_ckpts: BTreeSet::new(),
        }
    }

    fn active_slots(&self) -> u32 {
        self.num_slots.saturating_sub(self.free_slots.len() as u32)
    }

    fn pinned_ckpt_slots(&self) -> u32 {
        self.ckpt_meta
            .iter()
            .filter(|m| m.is_some_and(|meta| meta.pin_count > 0))
            .count() as u32
    }

    fn can_obtain_ckpt_slot(&self) -> bool {
        !self.free_ckpt_slots.is_empty() || !self.unpinned_ckpts.is_empty()
    }

    fn pin_ckpt(&mut self, ckpt_slot: u32) {
        let Some(meta) = self.ckpt_meta[ckpt_slot as usize].as_mut() else {
            return;
        };
        if meta.pin_count == 0 {
            self.unpinned_ckpts
                .remove(&(meta.last_used_tick, ckpt_slot));
        }
        meta.pin_count += 1;
    }

    fn unpin_ckpt(&mut self, ckpt_slot: u32, tick: u64) {
        let Some(meta) = self.ckpt_meta[ckpt_slot as usize].as_mut() else {
            return;
        };
        debug_assert!(meta.pin_count > 0);
        meta.pin_count -= 1;
        meta.last_used_tick = tick;
        if meta.pin_count == 0 {
            self.unpinned_ckpts.insert((tick, ckpt_slot));
        }
    }

    fn touch_ckpt(&mut self, ckpt_slot: u32, tick: u64) {
        let Some(meta) = self.ckpt_meta[ckpt_slot as usize].as_mut() else {
            return;
        };
        if meta.pin_count == 0 {
            self.unpinned_ckpts
                .remove(&(meta.last_used_tick, ckpt_slot));
            meta.last_used_tick = tick;
            self.unpinned_ckpts.insert((tick, ckpt_slot));
        } else {
            meta.last_used_tick = tick;
        }
    }
}

#[derive(Debug)]
enum PoolState {
    Paged(PagedPool),
    Fixed(FixedSlotPool),
}

impl PoolState {
    fn spec(&self) -> &StateSpec {
        match self {
            Self::Paged(p) => &p.spec,
            Self::Fixed(f) => &f.spec,
        }
    }

    fn is_paged(&self) -> bool {
        matches!(self, Self::Paged(_))
    }

    fn as_paged(&self) -> Option<&PagedPool> {
        match self {
            Self::Paged(p) => Some(p),
            Self::Fixed(_) => None,
        }
    }

    fn as_paged_mut(&mut self) -> Option<&mut PagedPool> {
        match self {
            Self::Paged(p) => Some(p),
            Self::Fixed(_) => None,
        }
    }

    fn as_fixed(&self) -> Option<&FixedSlotPool> {
        match self {
            Self::Paged(_) => None,
            Self::Fixed(f) => Some(f),
        }
    }

    fn as_fixed_mut(&mut self) -> Option<&mut FixedSlotPool> {
        match self {
            Self::Paged(_) => None,
            Self::Fixed(f) => Some(f),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RadixPagedBlock {
    end_pos: u32,
    physical_page: u32,
}

#[derive(Debug, Clone, Copy)]
struct RadixCkpt {
    pos: u32,
    ckpt_slot: u32,
}

#[derive(Debug, Clone)]
struct RadixNode {
    parent: Option<usize>,
    start_depth: u32,
    depth: u32,
    edge_tokens: Vec<u32>,
    children: HashMap<u32, usize>,
    paged_blocks: Vec<Vec<RadixPagedBlock>>,
    checkpoints: Vec<Vec<RadixCkpt>>,
    last_used_tick: u64,
}

impl RadixNode {
    fn new(
        parent: Option<usize>,
        start_depth: u32,
        depth: u32,
        edge_tokens: Vec<u32>,
        num_pools: usize,
        tick: u64,
    ) -> Self {
        Self {
            parent,
            start_depth,
            depth,
            edge_tokens,
            children: HashMap::new(),
            paged_blocks: vec![Vec::new(); num_pools],
            checkpoints: vec![Vec::new(); num_pools],
            last_used_tick: tick,
        }
    }

    fn max_stored_end_pos(&self) -> u32 {
        let max_page = self
            .paged_blocks
            .iter()
            .filter_map(|v| v.last().map(|b| b.end_pos))
            .max()
            .unwrap_or(0);
        let max_ckpt = self
            .checkpoints
            .iter()
            .filter_map(|v| v.last().map(|c| c.pos))
            .max()
            .unwrap_or(0);
        max_page.max(max_ckpt)
    }

    fn is_storage_empty(&self) -> bool {
        self.paged_blocks.iter().all(Vec::is_empty) && self.checkpoints.iter().all(Vec::is_empty)
    }
}

#[derive(Debug)]
struct RadixTree {
    num_pools: usize,
    nodes: Vec<Option<RadixNode>>,
    free_node_ids: Vec<usize>,
    lru_leaves: BTreeSet<(u64, usize)>,
    tick: u64,
}

impl RadixTree {
    fn new(num_pools: usize) -> Self {
        let root = RadixNode::new(None, 0, 0, Vec::new(), num_pools, 0);
        Self {
            num_pools,
            nodes: vec![Some(root)],
            free_node_ids: Vec::new(),
            lru_leaves: BTreeSet::new(),
            tick: 1,
        }
    }

    fn next_tick(&mut self) -> u64 {
        let t = self.tick;
        self.tick = self.tick.wrapping_add(1);
        t
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        if let Some(id) = self.free_node_ids.pop() {
            self.nodes[id] = Some(node);
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(Some(node));
            id
        }
    }

    fn node(&self, id: usize) -> &RadixNode {
        self.nodes[id].as_ref().expect("valid radix node")
    }

    fn node_mut(&mut self, id: usize) -> &mut RadixNode {
        self.nodes[id].as_mut().expect("valid radix node")
    }

    fn touch_node(&mut self, id: usize, tick: u64) {
        if id == ROOT_NODE_ID {
            return;
        }
        let (old_tick, is_leaf) = {
            let n = self.node(id);
            (n.last_used_tick, n.children.is_empty())
        };
        if is_leaf {
            self.lru_leaves.remove(&(old_tick, id));
        }
        self.node_mut(id).last_used_tick = tick;
        if is_leaf {
            self.lru_leaves.insert((tick, id));
        }
    }

    /// Walks the longest matching prefix of `tokens`, returning `(matched_tokens, path)`
    /// where each path item is `(node_id, matched_end_depth)`.
    fn walk_match(&self, tokens: &[u32]) -> (u32, Vec<(usize, u32)>) {
        let mut cur = ROOT_NODE_ID;
        let mut pos: u32 = 0;
        let mut path = Vec::new();

        while (pos as usize) < tokens.len() {
            let first = tokens[pos as usize];
            let Some(&child_id) = self.node(cur).children.get(&first) else {
                break;
            };
            let child = self.node(child_id);
            let common = common_prefix_len(&child.edge_tokens, &tokens[pos as usize..]);
            debug_assert!(common > 0);
            let matched_end = child.start_depth + common as u32;
            path.push((child_id, matched_end));
            pos = matched_end;
            if common < child.edge_tokens.len() {
                break;
            }
            cur = child_id;
        }

        (pos, path)
    }

    /// Ensures a radix path covering `tokens` exists (splitting edges if divergent),
    /// returning the ordered list of node IDs from root-child down to the node ending at `tokens.len()`.
    fn ensure_path(&mut self, tokens: &[u32], pools: &mut [PoolState]) -> Vec<usize> {
        if tokens.is_empty() {
            return Vec::new();
        }
        let tick = self.next_tick();
        let mut cur = ROOT_NODE_ID;
        let mut pos: u32 = 0;
        let mut path = Vec::new();

        while (pos as usize) < tokens.len() {
            let first = tokens[pos as usize];
            let child_opt = self.node(cur).children.get(&first).copied();

            match child_opt {
                Some(child_id) => {
                    let (start_depth, edge_len, common) = {
                        let child = self.node(child_id);
                        let common = common_prefix_len(&child.edge_tokens, &tokens[pos as usize..]);
                        (child.start_depth, child.edge_tokens.len(), common)
                    };
                    if common == edge_len {
                        self.touch_node(child_id, tick);
                        path.push(child_id);
                        pos = start_depth + common as u32;
                        cur = child_id;
                    } else {
                        let split_depth = start_depth + common as u32;
                        let mid_id = self.split_node(child_id, split_depth, tick, pools);
                        path.push(mid_id);
                        pos = split_depth;
                        cur = mid_id;
                    }
                }
                None => {
                    // Extend leaf in-place when cur has no children and is non-root;
                    // otherwise attach a new leaf child.
                    let can_extend = cur != ROOT_NODE_ID && self.node(cur).children.is_empty();
                    if can_extend {
                        let old_tick = self.node(cur).last_used_tick;
                        self.lru_leaves.remove(&(old_tick, cur));
                        {
                            let n = self.node_mut(cur);
                            n.edge_tokens.extend_from_slice(&tokens[pos as usize..]);
                            n.depth = tokens.len() as u32;
                            n.last_used_tick = tick;
                        }
                        self.lru_leaves.insert((tick, cur));
                        break;
                    }

                    let leaf_node = RadixNode::new(
                        Some(cur),
                        pos,
                        tokens.len() as u32,
                        tokens[pos as usize..].to_vec(),
                        self.num_pools,
                        tick,
                    );
                    let leaf_id = self.alloc_node(leaf_node);
                    self.node_mut(cur).children.insert(first, leaf_id);
                    self.lru_leaves.insert((tick, leaf_id));
                    path.push(leaf_id);
                    break;
                }
            }
        }

        path
    }

    fn split_node(
        &mut self,
        child_id: usize,
        split_depth: u32,
        tick: u64,
        pools: &mut [PoolState],
    ) -> usize {
        let (parent_id, old_start, prefix_len, first_prefix, first_suffix, suffix_tokens, old_tick) = {
            let child = self.node(child_id);
            let prefix_len = (split_depth - child.start_depth) as usize;
            (
                child.parent.expect("non-root child has parent"),
                child.start_depth,
                prefix_len,
                child.edge_tokens[0],
                child.edge_tokens[prefix_len],
                child.edge_tokens[prefix_len..].to_vec(),
                child.last_used_tick,
            )
        };

        let mut mid = RadixNode::new(
            Some(parent_id),
            old_start,
            split_depth,
            self.node(child_id).edge_tokens[..prefix_len].to_vec(),
            self.num_pools,
            tick,
        );

        let num_pools = self.num_pools;
        let moved_ckpts: Vec<(usize, u32)> = {
            let child = self.node_mut(child_id);
            child.edge_tokens = suffix_tokens;
            child.start_depth = split_depth;

            for state_idx in 0..num_pools {
                let split_idx =
                    child.paged_blocks[state_idx].partition_point(|b| b.end_pos <= split_depth);
                if split_idx > 0 {
                    let moved: Vec<RadixPagedBlock> =
                        child.paged_blocks[state_idx].drain(..split_idx).collect();
                    mid.paged_blocks[state_idx] = moved;
                }
            }

            let mut moved_ckpts = Vec::new();
            for state_idx in 0..num_pools {
                let split_idx =
                    child.checkpoints[state_idx].partition_point(|c| c.pos <= split_depth);
                if split_idx > 0 {
                    let moved: Vec<RadixCkpt> =
                        child.checkpoints[state_idx].drain(..split_idx).collect();
                    for c in &moved {
                        moved_ckpts.push((state_idx, c.ckpt_slot));
                    }
                    mid.checkpoints[state_idx] = moved;
                }
            }
            moved_ckpts
        };

        mid.children.insert(first_suffix, child_id);
        let mid_id = self.alloc_node(mid);
        self.node_mut(child_id).parent = Some(mid_id);
        self.node_mut(parent_id)
            .children
            .insert(first_prefix, mid_id);

        for (state_idx, ckpt_slot) in moved_ckpts {
            if let Some(fixed) = pools[state_idx].as_fixed_mut() {
                if let Some(meta) = fixed.ckpt_meta[ckpt_slot as usize].as_mut() {
                    meta.node_id = mid_id;
                }
            }
        }

        // Preserve child_id's leaf status in lru_leaves if it is a leaf.
        if self.node(child_id).children.is_empty() {
            debug_assert!(self.lru_leaves.contains(&(old_tick, child_id)));
        }

        mid_id
    }

    fn delete_empty_leaf_upward(&mut self, mut leaf_id: usize) {
        while leaf_id != ROOT_NODE_ID {
            let (parent_id, first_tok, is_empty_leaf) = {
                let node = self.node(leaf_id);
                let empty = node.children.is_empty() && node.is_storage_empty();
                (
                    node.parent.expect("non-root has parent"),
                    node.edge_tokens[0],
                    empty,
                )
            };

            if !is_empty_leaf {
                // If this node is a childless leaf with trailing unbacked tokens, trim edge_tokens to max_stored_end_pos.
                if self.node(leaf_id).children.is_empty() {
                    let keep_depth = self.node(leaf_id).max_stored_end_pos();
                    let tick = self.node(leaf_id).last_used_tick;
                    let start = self.node(leaf_id).start_depth;
                    if keep_depth > start {
                        let new_len = (keep_depth - start) as usize;
                        let n = self.node_mut(leaf_id);
                        n.edge_tokens.truncate(new_len);
                        n.depth = keep_depth;
                        self.lru_leaves.insert((tick, leaf_id));
                    }
                }
                break;
            }

            let old_tick = self.node(leaf_id).last_used_tick;
            self.lru_leaves.remove(&(old_tick, leaf_id));
            self.node_mut(parent_id).children.remove(&first_tok);
            self.nodes[leaf_id] = None;
            self.free_node_ids.push(leaf_id);

            if parent_id == ROOT_NODE_ID || !self.node(parent_id).children.is_empty() {
                break;
            }
            // Parent just became childless; check whether it needs trimming or removal.
            let parent_keep = self.node(parent_id).max_stored_end_pos();
            let parent_start = self.node(parent_id).start_depth;
            if parent_keep <= parent_start {
                leaf_id = parent_id;
            } else {
                let new_len = (parent_keep - parent_start) as usize;
                let tick = self.node(parent_id).last_used_tick;
                let p = self.node_mut(parent_id);
                p.edge_tokens.truncate(new_len);
                p.depth = parent_keep;
                self.lru_leaves.insert((tick, parent_id));
                break;
            }
        }
    }

    fn evict_one_page(&mut self, target_state_idx: usize, pools: &mut [PoolState]) -> Option<u32> {
        let mut skipped = Vec::new();
        let mut reclaimed = None;

        while let Some((tick, leaf_id)) = self.lru_leaves.pop_first() {
            let can_pop_tail = {
                let leaf = self.node(leaf_id);
                if let Some(&tail_block) = leaf.paged_blocks[target_state_idx].last() {
                    let target_end = tail_block.end_pos;
                    // Tail block and all blocks/checkpoints at >= target_end must be unpinned.
                    let all_pages_unpinned = (0..self.num_pools).all(|s_idx| {
                        let Some(paged) = pools[s_idx].as_paged() else {
                            return true;
                        };
                        leaf.paged_blocks[s_idx]
                            .iter()
                            .rev()
                            .take_while(|b| b.end_pos >= target_end)
                            .all(|b| paged.refcounts[b.physical_page as usize] == 0)
                    });
                    let all_ckpts_unpinned = (0..self.num_pools).all(|s_idx| {
                        let Some(fixed) = pools[s_idx].as_fixed() else {
                            return true;
                        };
                        leaf.checkpoints[s_idx]
                            .iter()
                            .rev()
                            .take_while(|c| c.pos >= target_end)
                            .all(|c| {
                                fixed.ckpt_meta[c.ckpt_slot as usize]
                                    .is_none_or(|m| m.pin_count == 0)
                            })
                    });
                    all_pages_unpinned && all_ckpts_unpinned
                } else {
                    false
                }
            };

            if !can_pop_tail {
                skipped.push((tick, leaf_id));
                continue;
            }

            let target_block = self.node_mut(leaf_id).paged_blocks[target_state_idx]
                .pop()
                .expect("checked non-empty");
            let target_end = target_block.end_pos;
            if let Some(paged) = pools[target_state_idx].as_paged_mut() {
                paged.set_in_radix(target_block.physical_page, false);
            }
            reclaimed = Some(target_block.physical_page);

            // Also evict any sibling-state blocks/checkpoints at >= target_end so depth stays < target_end.
            for (s_idx, pool) in pools.iter_mut().enumerate().take(self.num_pools) {
                if s_idx == target_state_idx {
                    continue;
                }
                while self.node(leaf_id).paged_blocks[s_idx]
                    .last()
                    .is_some_and(|b| b.end_pos >= target_end)
                {
                    let b = self.node_mut(leaf_id).paged_blocks[s_idx]
                        .pop()
                        .expect("checked");
                    if let Some(paged) = pool.as_paged_mut() {
                        paged.set_in_radix(b.physical_page, false);
                        paged.free_pages.push(b.physical_page);
                    }
                }
            }
            for (s_idx, pool) in pools.iter_mut().enumerate().take(self.num_pools) {
                while self.node(leaf_id).checkpoints[s_idx]
                    .last()
                    .is_some_and(|c| c.pos >= target_end)
                {
                    let c = self.node_mut(leaf_id).checkpoints[s_idx]
                        .pop()
                        .expect("checked");
                    if let Some(fixed) = pool.as_fixed_mut() {
                        if let Some(meta) = fixed.ckpt_meta[c.ckpt_slot as usize].take() {
                            fixed
                                .unpinned_ckpts
                                .remove(&(meta.last_used_tick, c.ckpt_slot));
                            fixed.free_ckpt_slots.push(c.ckpt_slot);
                        }
                    }
                }
            }

            let max_rem = self.node(leaf_id).max_stored_end_pos();
            let start = self.node(leaf_id).start_depth;
            if max_rem <= start {
                self.delete_empty_leaf_upward(leaf_id);
            } else {
                let n = self.node_mut(leaf_id);
                n.edge_tokens.truncate((max_rem - start) as usize);
                n.depth = max_rem;
                self.lru_leaves.insert((tick, leaf_id));
            }
            break;
        }

        for entry in skipped {
            self.lru_leaves.insert(entry);
        }
        if reclaimed.is_some() {
            return reclaimed;
        }

        self.evict_unpinned_non_tail_page(target_state_idx, pools)
    }

    fn subtree_has_pinned_ckpt(&self, root_id: usize, min_pos: u32, pools: &[PoolState]) -> bool {
        let mut stack = vec![(root_id, true)];
        while let Some((nid, is_root)) = stack.pop() {
            let n = self.node(nid);
            for (s_idx, pool) in pools.iter().enumerate().take(self.num_pools) {
                let Some(fixed) = pool.as_fixed() else {
                    continue;
                };
                for ckpt in &n.checkpoints[s_idx] {
                    if (!is_root || ckpt.pos >= min_pos)
                        && fixed.ckpt_meta[ckpt.ckpt_slot as usize].is_some_and(|m| m.pin_count > 0)
                    {
                        return true;
                    }
                }
            }
            for &child_id in n.children.values() {
                stack.push((child_id, false));
            }
        }
        false
    }

    fn evict_unpinned_non_tail_page(
        &mut self,
        target_state_idx: usize,
        pools: &mut [PoolState],
    ) -> Option<u32> {
        let paged = pools[target_state_idx].as_paged()?;
        let mut best: Option<(u64, usize, usize)> = None;
        for (node_id, node_opt) in self.nodes.iter().enumerate() {
            if node_id == ROOT_NODE_ID {
                continue;
            }
            let Some(node) = node_opt.as_ref() else {
                continue;
            };
            if let Some((b_idx, block)) = node.paged_blocks[target_state_idx]
                .iter()
                .enumerate()
                .rev()
                .find(|(_, b)| paged.refcounts[b.physical_page as usize] == 0)
            {
                if !self.subtree_has_pinned_ckpt(node_id, block.end_pos, pools)
                    && best.is_none_or(|(best_tick, _, _)| node.last_used_tick < best_tick)
                {
                    best = Some((node.last_used_tick, node_id, b_idx));
                }
            }
        }

        let (_, node_id, b_idx) = best?;
        let target_block = self.node_mut(node_id).paged_blocks[target_state_idx].remove(b_idx);
        let target_end = target_block.end_pos;
        if let Some(paged) = pools[target_state_idx].as_paged_mut() {
            paged.set_in_radix(target_block.physical_page, false);
        }

        let num_pools = self.num_pools;
        let drained_target: Vec<RadixPagedBlock> = self.node_mut(node_id).paged_blocks
            [target_state_idx]
            .drain(b_idx..)
            .collect();
        if let Some(paged) = pools[target_state_idx].as_paged_mut() {
            for b in drained_target {
                paged.set_in_radix(b.physical_page, false);
                if paged.refcounts[b.physical_page as usize] == 0 {
                    paged.free_pages.push(b.physical_page);
                }
            }
        }

        for (s_idx, pool) in pools.iter_mut().enumerate().take(num_pools) {
            if s_idx == target_state_idx {
                continue;
            }
            let split_idx =
                self.node(node_id).paged_blocks[s_idx].partition_point(|b| b.end_pos < target_end);
            let drained: Vec<RadixPagedBlock> = self.node_mut(node_id).paged_blocks[s_idx]
                .drain(split_idx..)
                .collect();
            if let Some(paged) = pool.as_paged_mut() {
                for b in drained {
                    paged.set_in_radix(b.physical_page, false);
                    if paged.refcounts[b.physical_page as usize] == 0 {
                        paged.free_pages.push(b.physical_page);
                    }
                }
            }
        }

        for (s_idx, pool) in pools.iter_mut().enumerate().take(num_pools) {
            let split_idx =
                self.node(node_id).checkpoints[s_idx].partition_point(|c| c.pos < target_end);
            let drained: Vec<RadixCkpt> = self.node_mut(node_id).checkpoints[s_idx]
                .drain(split_idx..)
                .collect();
            if let Some(fixed) = pool.as_fixed_mut() {
                for c in drained {
                    if let Some(meta) = fixed.ckpt_meta[c.ckpt_slot as usize].take() {
                        fixed
                            .unpinned_ckpts
                            .remove(&(meta.last_used_tick, c.ckpt_slot));
                        fixed.free_ckpt_slots.push(c.ckpt_slot);
                    }
                }
            }
        }

        let mut children_stack: Vec<usize> = self
            .node_mut(node_id)
            .children
            .drain()
            .map(|(_, c)| c)
            .collect();
        while let Some(desc_id) = children_stack.pop() {
            let desc = self.nodes[desc_id].take().expect("valid descendant");
            if desc.children.is_empty() {
                self.lru_leaves.remove(&(desc.last_used_tick, desc_id));
            } else {
                children_stack.extend(desc.children.into_values());
            }
            for (s_idx, blocks) in desc.paged_blocks.into_iter().enumerate() {
                if let Some(paged) = pools[s_idx].as_paged_mut() {
                    for b in blocks {
                        paged.set_in_radix(b.physical_page, false);
                        if paged.refcounts[b.physical_page as usize] == 0 {
                            paged.free_pages.push(b.physical_page);
                        }
                    }
                }
            }
            for (s_idx, ckpts) in desc.checkpoints.into_iter().enumerate() {
                if let Some(fixed) = pools[s_idx].as_fixed_mut() {
                    for c in ckpts {
                        if let Some(meta) = fixed.ckpt_meta[c.ckpt_slot as usize].take() {
                            fixed
                                .unpinned_ckpts
                                .remove(&(meta.last_used_tick, c.ckpt_slot));
                            fixed.free_ckpt_slots.push(c.ckpt_slot);
                        }
                    }
                }
            }
            self.free_node_ids.push(desc_id);
        }

        self.delete_empty_leaf_upward(node_id);
        Some(target_block.physical_page)
    }

    fn evict_one_ckpt(&mut self, state_idx: usize, pools: &mut [PoolState]) -> Option<u32> {
        let fixed = pools[state_idx].as_fixed_mut()?;
        let (tick, ckpt_slot) = fixed.unpinned_ckpts.pop_first()?;
        let meta = fixed.ckpt_meta[ckpt_slot as usize].take()?;
        debug_assert_eq!(meta.last_used_tick, tick);
        debug_assert_eq!(meta.pin_count, 0);

        let node = self.node_mut(meta.node_id);
        if let Some(idx) = node.checkpoints[state_idx]
            .iter()
            .position(|c| c.ckpt_slot == ckpt_slot)
        {
            node.checkpoints[state_idx].remove(idx);
        }
        let is_leaf = node.children.is_empty();
        if is_leaf {
            self.delete_empty_leaf_upward(meta.node_id);
        }
        Some(ckpt_slot)
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    let limit = a.len().min(b.len());
    let mut i = 0;
    while i < limit && a[i] == b[i] {
        i += 1;
    }
    i
}

#[derive(Debug, Clone)]
struct RequestEntry {
    tokens: Vec<u32>,
    committed_len: u32,
    reserved_len: u32,
    paged_pages: Vec<Vec<u32>>,
    bound_prefix_pages: Vec<u32>,
    fixed_slots: Vec<Option<u32>>,
    restore_pins: Vec<(usize, u32)>,
    pending_ckpts: Vec<(usize, u32, u32)>,
}

impl RequestEntry {
    fn new(num_pools: usize) -> Self {
        Self {
            tokens: Vec::new(),
            committed_len: 0,
            reserved_len: 0,
            paged_pages: vec![Vec::new(); num_pools],
            bound_prefix_pages: vec![0; num_pools],
            fixed_slots: vec![None; num_pools],
            restore_pins: Vec::new(),
            pending_ckpts: Vec::new(),
        }
    }
}

/// Model- and backend-agnostic multi-state cache manager and radix prefix cache.
#[derive(Debug)]
pub struct CacheManager {
    specs: Vec<StateSpec>,
    pools: Vec<PoolState>,
    state_index: HashMap<StateId, usize>,
    primary_paged_idx: Option<usize>,
    cost_gate_enabled: bool,
    radix: RadixTree,
    requests: HashMap<SlotHandle, RequestEntry>,
}

type AggregatedDemands = (Vec<(usize, u32)>, Vec<(usize, bool)>);

impl CacheManager {
    /// Creates a [`CacheManager`] after validating all [`StateSpec`] entries.
    ///
    /// # Panics
    /// Panics if `specs` contains duplicate [`StateId`]s or zero-valued capacities.
    #[must_use]
    pub fn new(specs: Vec<StateSpec>, cost_gate_enabled: bool) -> Self {
        Self::try_new(specs, cost_gate_enabled).expect("invalid StateSpec configuration")
    }

    /// Validated constructor returning [`CacheError::InvalidState`] on invalid [`StateSpec`]s.
    pub fn try_new(specs: Vec<StateSpec>, cost_gate_enabled: bool) -> Result<Self, CacheError> {
        let mut seen_ids = HashSet::with_capacity(specs.len());
        let mut state_index = HashMap::with_capacity(specs.len());
        let mut pools = Vec::with_capacity(specs.len());
        let mut primary_paged_idx = None;

        for (idx, spec) in specs.iter().enumerate() {
            if !seen_ids.insert(spec.id) {
                return Err(CacheError::InvalidState(format!(
                    "duplicate StateId {}",
                    spec.id.0
                )));
            }
            if spec.window_size == Some(0) {
                return Err(CacheError::InvalidState(format!(
                    "state '{}' has window_size == Some(0)",
                    spec.name
                )));
            }
            if spec.ckpt_stride == Some(0) {
                return Err(CacheError::InvalidState(format!(
                    "state '{}' has ckpt_stride == Some(0)",
                    spec.name
                )));
            }

            let pool = match spec.storage {
                StorageSpec::Paged {
                    page_size,
                    num_pages,
                    bytes_per_page,
                } => {
                    if page_size == 0 || num_pages == 0 || bytes_per_page == 0 {
                        return Err(CacheError::InvalidState(format!(
                            "paged state '{}' requires non-zero page_size, num_pages, and bytes_per_page",
                            spec.name
                        )));
                    }
                    if spec.kind == StateKind::SlidingWindow
                        && spec.prefix == PrefixReusePolicy::PageAligned
                    {
                        return Err(CacheError::InvalidState(format!(
                            "sliding-window paged state '{}' cannot use PageAligned prefix reuse",
                            spec.name
                        )));
                    }
                    if spec.prefix == PrefixReusePolicy::CheckpointBoundary {
                        return Err(CacheError::InvalidState(format!(
                            "paged state '{}' cannot use CheckpointBoundary prefix reuse",
                            spec.name
                        )));
                    }
                    if primary_paged_idx.is_none() {
                        primary_paged_idx = Some(idx);
                    }
                    PoolState::Paged(PagedPool::new(spec.clone(), page_size, num_pages))
                }
                StorageSpec::FixedSlot {
                    num_slots,
                    bytes_per_slot,
                    ckpt_slots,
                } => {
                    if num_slots == 0 || bytes_per_slot == 0 {
                        return Err(CacheError::InvalidState(format!(
                            "fixed-slot state '{}' requires non-zero num_slots and bytes_per_slot",
                            spec.name
                        )));
                    }
                    if spec.prefix == PrefixReusePolicy::PageAligned {
                        return Err(CacheError::InvalidState(format!(
                            "fixed-slot state '{}' cannot use PageAligned prefix reuse",
                            spec.name
                        )));
                    }
                    if ckpt_slots > u32::from(u16::MAX) || num_slots > u32::from(u16::MAX) {
                        return Err(CacheError::InvalidState(format!(
                            "fixed-slot state '{}' slot counts exceed 16-bit StateOp arg capacity",
                            spec.name
                        )));
                    }
                    PoolState::Fixed(FixedSlotPool::new(spec.clone(), num_slots, ckpt_slots))
                }
            };

            state_index.insert(spec.id, idx);
            pools.push(pool);
        }

        let num_pools = pools.len();
        Ok(Self {
            specs,
            pools,
            state_index,
            primary_paged_idx,
            cost_gate_enabled,
            radix: RadixTree::new(num_pools),
            requests: HashMap::new(),
        })
    }

    /// Returns registered state specifications.
    #[must_use]
    pub fn specs(&self) -> &[StateSpec] {
        &self.specs
    }

    /// Returns strictly free (unallocated, non-cached) physical pages for `state_id`.
    #[must_use]
    pub fn free_pages(&self, state_id: StateId) -> Option<u32> {
        let idx = *self.state_index.get(&state_id)?;
        self.pools[idx]
            .as_paged()
            .map(|p| p.free_pages.len() as u32)
    }

    /// Returns evictable (radix-cached, refcount == 0) physical pages for `state_id`.
    #[must_use]
    pub fn evictable_pages(&self, state_id: StateId) -> Option<u32> {
        let idx = *self.state_index.get(&state_id)?;
        self.pools[idx].as_paged().map(|p| p.evictable_count)
    }

    /// Returns total available (`free + evictable`) physical pages for `state_id`.
    #[must_use]
    pub fn available_pages(&self, state_id: StateId) -> Option<u32> {
        let idx = *self.state_index.get(&state_id)?;
        self.pools[idx].as_paged().map(PagedPool::available_pages)
    }

    /// Returns actively pinned (in-use by requests) physical pages for `state_id`.
    #[must_use]
    pub fn active_pages(&self, state_id: StateId) -> Option<u32> {
        let idx = *self.state_index.get(&state_id)?;
        self.pools[idx].as_paged().map(PagedPool::active_pages)
    }

    /// Returns configured total physical pages for `state_id`.
    #[must_use]
    pub fn total_pages(&self, state_id: StateId) -> Option<u32> {
        let idx = *self.state_index.get(&state_id)?;
        self.pools[idx].as_paged().map(|p| p.num_pages)
    }

    /// Returns free request slots for a `FixedSlot` state.
    #[must_use]
    pub fn free_slots(&self, state_id: StateId) -> Option<u32> {
        let idx = *self.state_index.get(&state_id)?;
        self.pools[idx]
            .as_fixed()
            .map(|f| f.free_slots.len() as u32)
    }

    /// Returns active request slots for a `FixedSlot` state.
    #[must_use]
    pub fn active_slots(&self, state_id: StateId) -> Option<u32> {
        let idx = *self.state_index.get(&state_id)?;
        self.pools[idx].as_fixed().map(FixedSlotPool::active_slots)
    }

    /// Returns free checkpoint slots for a `FixedSlot` state.
    #[must_use]
    pub fn free_ckpt_slots(&self, state_id: StateId) -> Option<u32> {
        let idx = *self.state_index.get(&state_id)?;
        self.pools[idx]
            .as_fixed()
            .map(|f| f.free_ckpt_slots.len() as u32)
    }

    /// Returns currently pinned checkpoint slots for a `FixedSlot` state.
    #[must_use]
    pub fn pinned_ckpt_slots(&self, state_id: StateId) -> Option<u32> {
        let idx = *self.state_index.get(&state_id)?;
        self.pools[idx]
            .as_fixed()
            .map(FixedSlotPool::pinned_ckpt_slots)
    }

    /// Returns the number of live request entries tracked by `CacheManager`.
    #[must_use]
    pub fn active_request_count(&self) -> usize {
        self.requests.len()
    }

    /// Returns total pinned pages across all `Paged` states (0 when all requests are released).
    #[must_use]
    pub fn leaked_pages(&self) -> u32 {
        self.pools
            .iter()
            .filter_map(PoolState::as_paged)
            .map(PagedPool::active_pages)
            .sum()
    }

    /// Returns the physical page currently mapped for `(handle, state_id, logical_page)`, if any.
    #[must_use]
    pub fn request_page(
        &self,
        handle: SlotHandle,
        state_id: StateId,
        logical_page: u32,
    ) -> Option<u32> {
        let state_idx = *self.state_index.get(&state_id)?;
        let req = self.requests.get(&handle)?;
        req.paged_pages[state_idx]
            .get(logical_page as usize)
            .copied()
    }

    /// Evicts all unreferenced entries from the radix cache back to free pools, returning pages freed.
    pub fn evict_unused(&mut self) -> u32 {
        let mut freed = 0;
        for s_idx in 0..self.pools.len() {
            if self.pools[s_idx].is_paged() {
                while let Some(phys) = self.radix.evict_one_page(s_idx, &mut self.pools) {
                    if let Some(paged) = self.pools[s_idx].as_paged_mut() {
                        paged.free_pages.push(phys);
                    }
                    freed += 1;
                }
            }
            if self.pools[s_idx].as_fixed().is_some() {
                while let Some(ckpt_slot) = self.radix.evict_one_ckpt(s_idx, &mut self.pools) {
                    if let Some(fixed) = self.pools[s_idx].as_fixed_mut() {
                        fixed.free_ckpt_slots.push(ckpt_slot);
                    }
                }
            }
        }
        freed
    }

    /// Non-mutating pre-check verifying all multi-state demands can be satisfied atomically.
    #[must_use]
    pub fn can_reserve_all(&self, demands: &[StateDemand]) -> bool {
        self.aggregate_demands(None, demands).is_ok()
    }

    /// Atomically reserves pages/slots across all demanded states, leaking zero capacity on `OutOfMemory`.
    pub fn try_reserve_all(
        &mut self,
        handle: SlotHandle,
        demands: &[StateDemand],
    ) -> Result<ReservationReceipt, CacheError> {
        let (page_demands, slot_demands) = self.aggregate_demands(Some(handle), demands)?;
        let mut reserved = Vec::with_capacity(demands.len());

        for (state_idx, count) in page_demands {
            if count == 0 {
                continue;
            }
            let mut pages = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let phys = self.alloc_paged_page(state_idx);
                pages.push(phys);
            }
            reserved.push(StateReserved::Paged { state_idx, pages });
        }

        for (state_idx, needs) in slot_demands {
            if !needs {
                continue;
            }
            let fixed = self.pools[state_idx]
                .as_fixed_mut()
                .expect("validated fixed pool");
            let slot = fixed.free_slots.pop().expect("validated free slot");
            reserved.push(StateReserved::FixedSlot {
                state_idx,
                slot: Some(slot),
            });
        }

        Ok(ReservationReceipt { handle, reserved })
    }

    /// Finalizes a [`ReservationReceipt`] into `handle`'s active tables and returns primary `PageDelta`s.
    pub fn commit_reservation(&mut self, receipt: ReservationReceipt) -> Vec<PageDelta> {
        let handle = receipt.handle;
        let num_pools = self.pools.len();
        let mut deltas = Vec::new();
        {
            let req = self
                .requests
                .entry(handle)
                .or_insert_with(|| RequestEntry::new(num_pools));

            for item in receipt.reserved {
                match item {
                    StateReserved::Paged { state_idx, pages } => {
                        let start_lp = req.paged_pages[state_idx].len() as u32;
                        for (offset, &phys) in pages.iter().enumerate() {
                            if Some(state_idx) == self.primary_paged_idx {
                                deltas.push(PageDelta {
                                    slot: handle.slot,
                                    logical_page: start_lp + offset as u32,
                                    physical_page: phys,
                                });
                            }
                        }
                        req.paged_pages[state_idx].extend_from_slice(&pages);
                    }
                    StateReserved::FixedSlot {
                        state_idx,
                        slot: Some(slot),
                    } => {
                        req.fixed_slots[state_idx] = Some(slot);
                        if let Some(fixed) = self.pools[state_idx].as_fixed_mut() {
                            fixed.slot_owners[slot as usize] = Some(handle);
                        }
                    }
                    StateReserved::FixedSlot { slot: None, .. } => {}
                }
            }

            if let Some(p_idx) = self.primary_paged_idx {
                if !req.tokens.is_empty() {
                    let page_size = self.pools[p_idx].as_paged().expect("paged").page_size;
                    let capacity_tokens =
                        (req.paged_pages[p_idx].len() as u32).saturating_mul(page_size);
                    let target = capacity_tokens.min(req.tokens.len() as u32);
                    req.committed_len = req.committed_len.max(target);
                    req.reserved_len = req.reserved_len.max(req.committed_len);
                }
            } else if !req.tokens.is_empty() && req.fixed_slots.iter().any(Option::is_some) {
                let target = req.tokens.len() as u32;
                req.committed_len = req.committed_len.max(target);
                req.reserved_len = req.reserved_len.max(target);
            }
        }

        self.publish_committed_pages(handle);
        deltas
    }

    /// Reverses an uncommitted [`ReservationReceipt`] without touching existing bindings.
    pub fn rollback_reservation(&mut self, receipt: ReservationReceipt) {
        for item in receipt.reserved {
            match item {
                StateReserved::Paged { state_idx, pages } => {
                    if let Some(paged) = self.pools[state_idx].as_paged_mut() {
                        for phys in pages {
                            paged.dec_ref(phys);
                        }
                    }
                }
                StateReserved::FixedSlot {
                    state_idx,
                    slot: Some(slot),
                } => {
                    if let Some(fixed) = self.pools[state_idx].as_fixed_mut() {
                        fixed.free_slots.push(slot);
                    }
                }
                StateReserved::FixedSlot { slot: None, .. } => {}
            }
        }
    }

    /// Probes prefix reuse opportunities across all registered states, returning a consistent [`RestorePlan`].
    pub fn match_prefix(&mut self, tokens: &[u32], recompute_cost_per_token: u64) -> RestorePlan {
        self.match_prefix_bounded(tokens, recompute_cost_per_token, tokens.len() as u32)
    }

    /// Probes prefix reuse bounded to at most `max_resume_pos`, aligning down to valid boundaries.
    pub fn match_prefix_bounded(
        &mut self,
        tokens: &[u32],
        recompute_cost_per_token: u64,
        max_resume_pos: u32,
    ) -> RestorePlan {
        let (matched_tokens, path) = self.radix.walk_match(tokens);
        if matched_tokens == 0 || max_resume_pos == 0 || self.pools.is_empty() {
            return RestorePlan {
                matched_tokens,
                resume_position: 0,
                restore_ops: 0,
                recompute_from: 0,
                estimated_reuse_cost: 0,
                estimated_recompute_cost: 0,
            };
        }

        // Any NonReusable state forces resume_position = 0 across the combined model state.
        if self
            .pools
            .iter()
            .any(|p| p.spec().prefix == PrefixReusePolicy::NonReusable)
        {
            return RestorePlan {
                matched_tokens,
                resume_position: 0,
                restore_ops: 0,
                recompute_from: 0,
                estimated_reuse_cost: 0,
                estimated_recompute_cost: 0,
            };
        }

        let limit = matched_tokens.min(max_resume_pos);
        let mut paged_bounds: Vec<(usize, u32, u32)> = Vec::new(); // (state_idx, page_size, max_contig_pos)
        let mut ckpt_positions_per_state: Vec<Vec<u32>> = Vec::new();

        for (s_idx, pool) in self.pools.iter().enumerate() {
            match pool.spec().prefix {
                PrefixReusePolicy::PageAligned => {
                    let Some(paged) = pool.as_paged() else {
                        return RestorePlan {
                            matched_tokens,
                            ..RestorePlan::default()
                        };
                    };
                    let contig = self.contiguous_paged_pos(&path, s_idx, paged.page_size, limit);
                    paged_bounds.push((s_idx, paged.page_size, contig));
                }
                PrefixReusePolicy::CheckpointBoundary => {
                    let mut positions = Vec::new();
                    for &(node_id, node_match_end) in &path {
                        let cap = node_match_end.min(limit);
                        for ckpt in &self.radix.node(node_id).checkpoints[s_idx] {
                            if ckpt.pos <= cap {
                                positions.push(ckpt.pos);
                            }
                        }
                    }
                    ckpt_positions_per_state.push(positions);
                }
                PrefixReusePolicy::NonReusable => unreachable!("checked above"),
            }
        }

        let min_paged_cap = paged_bounds
            .iter()
            .map(|&(_, _, c)| c)
            .min()
            .unwrap_or(limit);

        let candidate_resume = if ckpt_positions_per_state.is_empty() {
            if paged_bounds.is_empty() {
                0
            } else {
                let step = paged_bounds[0].1;
                let mut pos = (min_paged_cap / step) * step;
                while pos > 0 {
                    if paged_bounds
                        .iter()
                        .all(|&(_, ps, c)| pos <= c && pos.is_multiple_of(ps))
                    {
                        break;
                    }
                    pos = pos.saturating_sub(step);
                }
                pos
            }
        } else {
            let mut best = 0;
            for &pos in ckpt_positions_per_state[0].iter().rev() {
                if pos == 0 || pos > min_paged_cap {
                    continue;
                }
                let paged_ok = paged_bounds
                    .iter()
                    .all(|&(_, ps, c)| pos <= c && pos.is_multiple_of(ps));
                let ckpts_ok = ckpt_positions_per_state[1..]
                    .iter()
                    .all(|list| list.binary_search(&pos).is_ok());
                if paged_ok && ckpts_ok {
                    best = pos;
                    break;
                }
            }
            best
        };

        if candidate_resume == 0 {
            return RestorePlan {
                matched_tokens,
                resume_position: 0,
                restore_ops: 0,
                recompute_from: 0,
                estimated_reuse_cost: 0,
                estimated_recompute_cost: 0,
            };
        }

        let restore_ops = ckpt_positions_per_state.len() as u32;
        let paged_reuse_cost: u64 = (paged_bounds.len() as u64) * u64::from(candidate_resume);
        let ckpt_reuse_cost: u64 = u64::from(restore_ops) * CKPT_RESTORE_COST_UNITS;
        let estimated_reuse_cost = paged_reuse_cost.saturating_add(ckpt_reuse_cost);
        let estimated_recompute_cost =
            u64::from(candidate_resume).saturating_mul(recompute_cost_per_token);

        if self.cost_gate_enabled && estimated_reuse_cost >= estimated_recompute_cost {
            return RestorePlan {
                matched_tokens,
                resume_position: 0,
                restore_ops: 0,
                recompute_from: 0,
                estimated_reuse_cost,
                estimated_recompute_cost,
            };
        }

        RestorePlan {
            matched_tokens,
            resume_position: candidate_resume,
            restore_ops,
            recompute_from: candidate_resume,
            estimated_reuse_cost,
            estimated_recompute_cost,
        }
    }

    /// Binds reusable prefix pages and checkpoints up to `resume_pos` for `handle`.
    pub fn bind_prefix(
        &mut self,
        handle: SlotHandle,
        tokens: &[u32],
        resume_pos: u32,
    ) -> Result<Vec<PageDelta>, CacheError> {
        if self.requests.contains_key(&handle) {
            return Err(CacheError::InvalidState(format!(
                "slot handle (slot={}, gen={}) is already bound",
                handle.slot.0, handle.gen.0
            )));
        }
        if resume_pos as usize > tokens.len() {
            return Err(CacheError::InvalidState(format!(
                "resume_pos {resume_pos} exceeds tokens length {}",
                tokens.len()
            )));
        }

        let num_pools = self.pools.len();
        let mut entry = RequestEntry::new(num_pools);
        entry.tokens = tokens.to_vec();
        entry.committed_len = resume_pos;
        entry.reserved_len = resume_pos;

        if resume_pos == 0 {
            self.requests.insert(handle, entry);
            return Ok(Vec::new());
        }

        if self
            .pools
            .iter()
            .any(|p| p.spec().prefix == PrefixReusePolicy::NonReusable)
        {
            return Err(CacheError::InvalidState(
                "cannot bind non-zero resume_pos when a state is NonReusable".to_string(),
            ));
        }

        let (matched_tokens, path) = self.radix.walk_match(&tokens[..resume_pos as usize]);
        if matched_tokens < resume_pos {
            return Err(CacheError::InvalidState(format!(
                "prefix mismatch: requested resume_pos={resume_pos}, matched={matched_tokens}"
            )));
        }

        let mut bound_pages_per_state: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut ckpt_pins: Vec<(usize, u32)> = Vec::new();

        for (s_idx, pool) in self.pools.iter().enumerate() {
            match pool.spec().prefix {
                PrefixReusePolicy::PageAligned => {
                    let paged = pool.as_paged().ok_or_else(|| {
                        CacheError::InvalidState(format!(
                            "state '{}' uses PageAligned without Paged storage",
                            pool.spec().name
                        ))
                    })?;
                    if !resume_pos.is_multiple_of(paged.page_size) {
                        return Err(CacheError::InvalidState(format!(
                            "resume_pos {resume_pos} is not aligned to page_size {}",
                            paged.page_size
                        )));
                    }
                    let pages =
                        self.collect_paged_pages(&path, s_idx, paged.page_size, resume_pos)?;
                    bound_pages_per_state.push((s_idx, pages));
                }
                PrefixReusePolicy::CheckpointBoundary => {
                    let ckpt_slot =
                        self.find_ckpt_slot(&path, s_idx, resume_pos)
                            .ok_or_else(|| {
                                CacheError::InvalidState(format!(
                                    "missing checkpoint for state '{}' at pos={resume_pos}",
                                    pool.spec().name
                                ))
                            })?;
                    ckpt_pins.push((s_idx, ckpt_slot));
                }
                PrefixReusePolicy::NonReusable => unreachable!("checked above"),
            }
        }

        // Validation complete; now mutate refcounts, checkpoint pins, and LRU ticks.
        let tick = self.radix.next_tick();
        for &(node_id, _) in &path {
            self.radix.touch_node(node_id, tick);
        }

        let mut deltas = Vec::new();
        for (s_idx, pages) in bound_pages_per_state {
            if let Some(paged) = self.pools[s_idx].as_paged_mut() {
                for &phys in &pages {
                    paged.inc_ref(phys);
                }
            }
            if Some(s_idx) == self.primary_paged_idx {
                for (lp, &phys) in pages.iter().enumerate() {
                    deltas.push(PageDelta {
                        slot: handle.slot,
                        logical_page: lp as u32,
                        physical_page: phys,
                    });
                }
            }
            entry.bound_prefix_pages[s_idx] = pages.len() as u32;
            entry.paged_pages[s_idx] = pages;
        }

        for (s_idx, ckpt_slot) in &ckpt_pins {
            if let Some(fixed) = self.pools[*s_idx].as_fixed_mut() {
                fixed.pin_ckpt(*ckpt_slot);
                fixed.touch_ckpt(*ckpt_slot, tick);
            }
        }
        entry.restore_pins = ckpt_pins;

        self.requests.insert(handle, entry);
        Ok(deltas)
    }

    /// Attempts to save optional checkpoints at `pos` for all `CheckpointBoundary` states.
    ///
    /// Returns `true` if checkpoints exist/were saved at `pos`, or `false` if skipped cleanly
    /// (for example when not on a `ckpt_stride` boundary or when all `ckpt_slots` are pinned).
    pub fn maybe_save_checkpoint(&mut self, handle: SlotHandle, pos: u32) -> bool {
        if pos == 0 {
            return false;
        }
        let Some(req) = self.requests.get(&handle) else {
            return false;
        };
        if req.tokens.len() < pos as usize || req.reserved_len < pos {
            return false;
        }

        let ckpt_states: Vec<usize> = self
            .pools
            .iter()
            .enumerate()
            .filter_map(|(idx, p)| {
                let fixed = p.as_fixed()?;
                if p.spec().prefix == PrefixReusePolicy::CheckpointBoundary && fixed.ckpt_slots > 0
                {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();
        if ckpt_states.is_empty() {
            return false;
        }

        for &s_idx in &ckpt_states {
            let spec = self.pools[s_idx].spec();
            if let Some(stride) = spec.ckpt_stride {
                if !pos.is_multiple_of(stride) {
                    return false;
                }
            }
        }

        let prefix_tokens = req.tokens[..pos as usize].to_vec();
        let (matched, path) = self.radix.walk_match(&prefix_tokens);
        let existing_ckpts: Vec<Option<u32>> = ckpt_states
            .iter()
            .map(|&s_idx| {
                if matched >= pos {
                    self.find_ckpt_slot(&path, s_idx, pos)
                } else {
                    None
                }
            })
            .collect();
        let pending_for_pos: Vec<Option<u32>> = ckpt_states
            .iter()
            .map(|&s_idx| {
                req.pending_ckpts.iter().find_map(|&(ps, ckpt, p)| {
                    if ps == s_idx && p == pos {
                        Some(ckpt)
                    } else {
                        None
                    }
                })
            })
            .collect();

        // Atomic pre-check: every CheckpointBoundary state must either already have a checkpoint
        // at `pos`, already have reserved one in `pending_ckpts` for `pos`, have a free checkpoint
        // slot, or have an unpinned LRU checkpoint to evict.
        for (i, &s_idx) in ckpt_states.iter().enumerate() {
            if existing_ckpts[i].is_some() || pending_for_pos[i].is_some() {
                continue;
            }
            let Some(fixed) = self.pools[s_idx].as_fixed() else {
                return false;
            };
            if !fixed.can_obtain_ckpt_slot() {
                return false;
            }
        }

        // Allocate/evict any required checkpoint slots BEFORE ensure_path so evicting the last
        // checkpoint on an empty leaf cannot prune target_node_id out from under us.
        let mut allocated_ckpts: Vec<Option<u32>> = vec![None; ckpt_states.len()];
        for (i, &s_idx) in ckpt_states.iter().enumerate() {
            if existing_ckpts[i].is_some() {
                continue;
            }
            if let Some(pending_slot) = pending_for_pos[i] {
                if let Some(req_mut) = self.requests.get_mut(&handle) {
                    if let Some(idx) = req_mut
                        .pending_ckpts
                        .iter()
                        .position(|&(ps, ckpt, p)| ps == s_idx && ckpt == pending_slot && p == pos)
                    {
                        req_mut.pending_ckpts.remove(idx);
                    }
                }
                allocated_ckpts[i] = Some(pending_slot);
                continue;
            }
            let Some(ckpt_slot) = self.alloc_ckpt_slot(s_idx) else {
                for (j, slot_opt) in allocated_ckpts.into_iter().enumerate() {
                    if let Some(slot) = slot_opt {
                        if let Some(fixed) = self.pools[ckpt_states[j]].as_fixed_mut() {
                            fixed.free_ckpt_slots.push(slot);
                        }
                    }
                }
                return false;
            };
            allocated_ckpts[i] = Some(ckpt_slot);
        }

        // Publish full pages up to `pos` before attaching checkpoints so PageAligned & CheckpointBoundary stay aligned.
        if let Some(r) = self.requests.get_mut(&handle) {
            r.committed_len = r.committed_len.max(pos);
        }
        self.publish_committed_pages(handle);

        let inserted_path = self.radix.ensure_path(&prefix_tokens, &mut self.pools);
        let target_node_id = *inserted_path.last().expect("non-empty path");
        let tick = self.radix.next_tick();

        for (i, &s_idx) in ckpt_states.iter().enumerate() {
            if let Some(ckpt_slot) = existing_ckpts[i] {
                if let Some(fixed) = self.pools[s_idx].as_fixed_mut() {
                    fixed.touch_ckpt(ckpt_slot, tick);
                }
                continue;
            }
            let ckpt_slot = allocated_ckpts[i].expect("pre-allocated above");
            self.insert_ckpt_into_node(s_idx, target_node_id, pos, ckpt_slot, tick);
        }

        true
    }

    /// Commits a completed step into `RadixCache` (full aligned pages + reserved checkpoints).
    pub fn commit_step(&mut self, handle: SlotHandle, committed_len: u32, step_tokens: &[u32]) {
        let pending_to_promote: Vec<(usize, u32, u32)> = {
            let Some(req) = self.requests.get_mut(&handle) else {
                return;
            };
            if !step_tokens.is_empty() && (req.tokens.len() as u32) < committed_len {
                let start_pos = committed_len.saturating_sub(step_tokens.len() as u32) as usize;
                let overlap = req.tokens.len().saturating_sub(start_pos);
                if overlap < step_tokens.len() {
                    req.tokens.extend_from_slice(&step_tokens[overlap..]);
                }
            }
            req.committed_len = req.committed_len.max(committed_len);
            req.reserved_len = req.reserved_len.max(committed_len);

            let mut ready = Vec::new();
            let mut remaining = Vec::new();
            for (s_idx, ckpt_slot, pos) in req.pending_ckpts.drain(..) {
                if pos <= req.committed_len && req.tokens.len() >= pos as usize {
                    ready.push((s_idx, ckpt_slot, pos));
                } else {
                    remaining.push((s_idx, ckpt_slot, pos));
                }
            }
            req.pending_ckpts = remaining;
            ready
        };

        self.publish_committed_pages(handle);

        for (s_idx, ckpt_slot, pos) in pending_to_promote {
            let Some(prefix_tokens) = self
                .requests
                .get(&handle)
                .map(|r| r.tokens[..pos as usize].to_vec())
            else {
                if let Some(fixed) = self.pools[s_idx].as_fixed_mut() {
                    fixed.free_ckpt_slots.push(ckpt_slot);
                }
                continue;
            };
            let inserted_path = self.radix.ensure_path(&prefix_tokens, &mut self.pools);
            let target_node_id = *inserted_path.last().expect("non-empty path");
            let tick = self.radix.next_tick();

            if let Some(existing) = self.find_ckpt_slot_in_node(target_node_id, s_idx, pos) {
                if let Some(fixed) = self.pools[s_idx].as_fixed_mut() {
                    fixed.touch_ckpt(existing, tick);
                    fixed.free_ckpt_slots.push(ckpt_slot);
                }
            } else {
                self.insert_ckpt_into_node(s_idx, target_node_id, pos, ckpt_slot, tick);
            }
        }
    }

    /// Releases all pages, fixed slots, and checkpoint pins held by `handle` (idempotent).
    pub fn release_request(&mut self, handle: SlotHandle) {
        let Some(req) = self.requests.remove(&handle) else {
            return;
        };
        let tick = self.radix.next_tick();

        for (s_idx, pages) in req.paged_pages.into_iter().enumerate() {
            if let Some(paged) = self.pools[s_idx].as_paged_mut() {
                for phys in pages {
                    paged.dec_ref(phys);
                }
            }
        }

        for (s_idx, slot_opt) in req.fixed_slots.into_iter().enumerate() {
            if let Some(slot) = slot_opt {
                if let Some(fixed) = self.pools[s_idx].as_fixed_mut() {
                    fixed.slot_owners[slot as usize] = None;
                    fixed.free_slots.push(slot);
                }
            }
        }

        for (s_idx, ckpt_slot) in req.restore_pins {
            if let Some(fixed) = self.pools[s_idx].as_fixed_mut() {
                fixed.unpin_ckpt(ckpt_slot, tick);
            }
        }

        for (s_idx, ckpt_slot, _pos) in req.pending_ckpts {
            if let Some(fixed) = self.pools[s_idx].as_fixed_mut() {
                fixed.free_ckpt_slots.push(ckpt_slot);
            }
        }
    }

    fn aggregate_demands(
        &self,
        handle: Option<SlotHandle>,
        demands: &[StateDemand],
    ) -> Result<AggregatedDemands, CacheError> {
        let num_pools = self.pools.len();
        let mut page_totals = vec![0u32; num_pools];
        let mut slot_needed = vec![false; num_pools];

        for demand in demands {
            let &s_idx = self.state_index.get(&demand.state_id).ok_or_else(|| {
                CacheError::InvalidState(format!("unknown StateId {}", demand.state_id.0))
            })?;
            match &self.pools[s_idx] {
                PoolState::Paged(_) => {
                    page_totals[s_idx] = page_totals[s_idx].saturating_add(demand.additional_pages);
                }
                PoolState::Fixed(_) => {
                    if demand.additional_pages > 0 {
                        return Err(CacheError::InvalidState(format!(
                            "fixed-slot state {} cannot reserve {} pages",
                            demand.state_id.0, demand.additional_pages
                        )));
                    }
                    if demand.needs_slot {
                        let already_owns = handle
                            .and_then(|h| self.requests.get(&h))
                            .is_some_and(|r| r.fixed_slots[s_idx].is_some());
                        if !already_owns {
                            slot_needed[s_idx] = true;
                        }
                    }
                }
            }
        }

        for (s_idx, pool) in self.pools.iter().enumerate() {
            match pool {
                PoolState::Paged(paged) => {
                    let needed = page_totals[s_idx];
                    let available = paged.available_pages();
                    if available < needed {
                        return Err(CacheError::OutOfMemory { needed, available });
                    }
                }
                PoolState::Fixed(fixed) => {
                    let needed = u32::from(slot_needed[s_idx]);
                    let available = fixed.free_slots.len() as u32;
                    if available < needed {
                        return Err(CacheError::OutOfMemory { needed, available });
                    }
                }
            }
        }

        Ok((
            page_totals.into_iter().enumerate().collect(),
            slot_needed.into_iter().enumerate().collect(),
        ))
    }

    fn alloc_paged_page(&mut self, state_idx: usize) -> u32 {
        let free_opt = self.pools[state_idx]
            .as_paged_mut()
            .expect("paged pool")
            .free_pages
            .pop();
        let phys = if let Some(p) = free_opt {
            p
        } else {
            self.radix
                .evict_one_page(state_idx, &mut self.pools)
                .expect("pre-checked available_pages covers eviction")
        };
        let paged = self.pools[state_idx].as_paged_mut().expect("paged pool");
        paged.inc_ref(phys);
        phys
    }

    fn alloc_ckpt_slot(&mut self, state_idx: usize) -> Option<u32> {
        let free_opt = self.pools[state_idx].as_fixed_mut()?.free_ckpt_slots.pop();
        if free_opt.is_some() {
            return free_opt;
        }
        self.radix.evict_one_ckpt(state_idx, &mut self.pools)
    }

    fn insert_ckpt_into_node(
        &mut self,
        state_idx: usize,
        node_id: usize,
        pos: u32,
        ckpt_slot: u32,
        tick: u64,
    ) {
        if let Some(fixed) = self.pools[state_idx].as_fixed_mut() {
            fixed.ckpt_meta[ckpt_slot as usize] = Some(CkptSlotMeta {
                node_id,
                pin_count: 0,
                last_used_tick: tick,
            });
            fixed.unpinned_ckpts.insert((tick, ckpt_slot));
        }
        let ckpts = &mut self.radix.node_mut(node_id).checkpoints[state_idx];
        let insert_idx = ckpts.partition_point(|c| c.pos < pos);
        ckpts.insert(insert_idx, RadixCkpt { pos, ckpt_slot });
    }

    fn find_ckpt_slot_in_node(&self, node_id: usize, state_idx: usize, pos: u32) -> Option<u32> {
        let ckpts = &self.radix.node(node_id).checkpoints[state_idx];
        let idx = ckpts.binary_search_by_key(&pos, |c| c.pos).ok()?;
        Some(ckpts[idx].ckpt_slot)
    }

    fn find_ckpt_slot(&self, path: &[(usize, u32)], state_idx: usize, pos: u32) -> Option<u32> {
        for &(node_id, match_end) in path {
            if match_end < pos {
                continue;
            }
            if let Some(slot) = self.find_ckpt_slot_in_node(node_id, state_idx, pos) {
                return Some(slot);
            }
        }
        None
    }

    fn contiguous_paged_pos(
        &self,
        path: &[(usize, u32)],
        state_idx: usize,
        page_size: u32,
        limit: u32,
    ) -> u32 {
        let mut expected_end = page_size;
        let mut last_valid = 0;

        for &(node_id, match_end) in path {
            let cap = match_end.min(limit);
            for block in &self.radix.node(node_id).paged_blocks[state_idx] {
                if block.end_pos > cap {
                    return last_valid;
                }
                if block.end_pos == expected_end {
                    last_valid = block.end_pos;
                    expected_end = expected_end.saturating_add(page_size);
                } else {
                    return last_valid;
                }
            }
        }
        last_valid
    }

    fn collect_paged_pages(
        &self,
        path: &[(usize, u32)],
        state_idx: usize,
        page_size: u32,
        target_pos: u32,
    ) -> Result<Vec<u32>, CacheError> {
        let num_pages = (target_pos / page_size) as usize;
        let mut pages = Vec::with_capacity(num_pages);
        let mut expected_end = page_size;

        for &(node_id, match_end) in path {
            let cap = match_end.min(target_pos);
            for block in &self.radix.node(node_id).paged_blocks[state_idx] {
                if block.end_pos > cap {
                    break;
                }
                if block.end_pos != expected_end {
                    return Err(CacheError::InvalidState(format!(
                        "non-contiguous prefix page in state_idx={state_idx}: expected end_pos={expected_end}, found {}",
                        block.end_pos
                    )));
                }
                pages.push(block.physical_page);
                if block.end_pos == target_pos {
                    return Ok(pages);
                }
                expected_end = expected_end.saturating_add(page_size);
            }
        }

        Err(CacheError::InvalidState(format!(
            "incomplete prefix pages in state_idx={state_idx}: expected {target_pos}, collected {} pages",
            pages.len()
        )))
    }

    fn publish_committed_pages(&mut self, handle: SlotHandle) {
        let Some((tokens_len, committed_len)) = self
            .requests
            .get(&handle)
            .map(|r| (r.tokens.len() as u32, r.committed_len))
        else {
            return;
        };
        let eligible_tokens = tokens_len.min(committed_len);
        if eligible_tokens == 0 {
            return;
        }

        let mut max_aligned: u32 = 0;
        let mut per_state_pages: Vec<(usize, u32, Vec<u32>)> = Vec::new();
        for (s_idx, pool) in self.pools.iter().enumerate() {
            let Some(paged) = pool.as_paged() else {
                continue;
            };
            if paged.spec.prefix != PrefixReusePolicy::PageAligned {
                continue;
            }
            let full_pages = (eligible_tokens / paged.page_size) as usize;
            let aligned_len = (full_pages as u32) * paged.page_size;
            if aligned_len == 0 {
                continue;
            }
            if let Some(req) = self.requests.get(&handle) {
                if req.paged_pages[s_idx].len() >= full_pages {
                    max_aligned = max_aligned.max(aligned_len);
                    per_state_pages.push((
                        s_idx,
                        paged.page_size,
                        req.paged_pages[s_idx][..full_pages].to_vec(),
                    ));
                }
            }
        }

        if max_aligned == 0 {
            return;
        }

        let prefix_tokens = self.requests[&handle].tokens[..max_aligned as usize].to_vec();
        let path = self.radix.ensure_path(&prefix_tokens, &mut self.pools);

        for (s_idx, page_size, pages) in per_state_pages {
            let mut lp = 0usize;
            for &node_id in &path {
                let node_depth = self.radix.node(node_id).depth;
                while lp < pages.len() {
                    let end_pos = ((lp + 1) as u32) * page_size;
                    if end_pos > node_depth {
                        break;
                    }
                    let phys = pages[lp];
                    let blocks = &mut self.radix.node_mut(node_id).paged_blocks[s_idx];
                    let pos_idx = blocks.partition_point(|b| b.end_pos < end_pos);
                    if pos_idx < blocks.len() && blocks[pos_idx].end_pos == end_pos {
                        let existing = blocks[pos_idx].physical_page;
                        let is_unpinned = self.pools[s_idx]
                            .as_paged()
                            .is_some_and(|p| p.refcounts[existing as usize] == 0);
                        if is_unpinned && existing != phys {
                            blocks[pos_idx].physical_page = phys;
                            if let Some(paged) = self.pools[s_idx].as_paged_mut() {
                                paged.set_in_radix(existing, false);
                                paged.free_pages.push(existing);
                                paged.set_in_radix(phys, true);
                            }
                        }
                    } else {
                        blocks.insert(
                            pos_idx,
                            RadixPagedBlock {
                                end_pos,
                                physical_page: phys,
                            },
                        );
                        if let Some(paged) = self.pools[s_idx].as_paged_mut() {
                            paged.set_in_radix(phys, true);
                        }
                    }
                    lp += 1;
                }
            }
        }
    }

    fn required_pages_for_len(pool: &PagedPool, seq_len: u32) -> u32 {
        if seq_len == 0 {
            return 0;
        }
        match pool.spec.kind {
            StateKind::SlidingWindow => {
                let cap_pages = pool
                    .spec
                    .window_size
                    .map_or(u32::MAX, |w| w.div_ceil(pool.page_size).saturating_add(1));
                seq_len.div_ceil(pool.page_size).min(cap_pages)
            }
            _ => seq_len.div_ceil(pool.page_size),
        }
    }
}

impl CachePort for CacheManager {
    fn match_prefix(&mut self, tokens: &[u32], recompute_cost_per_token: u64) -> RestorePlan {
        CacheManager::match_prefix(self, tokens, recompute_cost_per_token)
    }

    fn match_prefix_bounded(
        &mut self,
        tokens: &[u32],
        recompute_cost_per_token: u64,
        max_resume_pos: u32,
    ) -> RestorePlan {
        CacheManager::match_prefix_bounded(self, tokens, recompute_cost_per_token, max_resume_pos)
    }

    fn bind_prefix(
        &mut self,
        handle: SlotHandle,
        tokens: &[u32],
        resume_pos: u32,
    ) -> Result<Vec<PageDelta>, CacheError> {
        CacheManager::bind_prefix(self, handle, tokens, resume_pos)
    }

    fn reserve_step(
        &mut self,
        items: &[StepReserveItem],
        decode_headroom_pages: u32,
    ) -> Result<StepCachePlan, CacheError> {
        let num_pools = self.pools.len();
        let mut page_adds_per_item: Vec<Vec<(usize, u32, u32)>> = Vec::with_capacity(items.len());
        let mut total_pages_needed = vec![0u32; num_pools];
        let mut total_slots_needed = vec![0u32; num_pools];
        let mut has_new_admission = false;

        for item in items {
            if item.new_seq_len < item.prev_seq_len {
                return Err(CacheError::InvalidState(format!(
                    "new_seq_len {} < prev_seq_len {} for slot {}",
                    item.new_seq_len, item.prev_seq_len, item.handle.slot.0
                )));
            }
            if item.is_new_admission {
                has_new_admission = true;
            }
            let existing_req = self.requests.get(&item.handle);
            let mut item_paged = Vec::new();
            for (s_idx, pool) in self.pools.iter().enumerate() {
                match pool {
                    PoolState::Paged(paged) => {
                        let existing_pages = existing_req.map_or_else(
                            || Self::required_pages_for_len(paged, item.prev_seq_len),
                            |r| r.paged_pages[s_idx].len() as u32,
                        );
                        let target_pages = Self::required_pages_for_len(paged, item.new_seq_len);
                        let add = target_pages.saturating_sub(existing_pages);
                        total_pages_needed[s_idx] = total_pages_needed[s_idx].saturating_add(add);
                        item_paged.push((s_idx, existing_pages, add));
                    }
                    PoolState::Fixed(_) => {
                        let already_owns =
                            existing_req.is_some_and(|r| r.fixed_slots[s_idx].is_some());
                        if !already_owns {
                            total_slots_needed[s_idx] = total_slots_needed[s_idx].saturating_add(1);
                        }
                    }
                }
            }
            page_adds_per_item.push(item_paged);
        }

        for (s_idx, pool) in self.pools.iter().enumerate() {
            match pool {
                PoolState::Paged(paged) => {
                    let needed = if has_new_admission && paged.spec.kind == StateKind::AppendOnly {
                        total_pages_needed[s_idx].saturating_add(decode_headroom_pages)
                    } else {
                        total_pages_needed[s_idx]
                    };
                    let available = paged.available_pages();
                    if available < needed {
                        return Err(CacheError::OutOfMemory { needed, available });
                    }
                }
                PoolState::Fixed(fixed) => {
                    let needed = total_slots_needed[s_idx];
                    let available = fixed.free_slots.len() as u32;
                    if available < needed {
                        return Err(CacheError::OutOfMemory { needed, available });
                    }
                }
            }
        }

        let mut page_deltas = Vec::new();
        let mut state_ops = Vec::new();

        for (idx, item) in items.iter().enumerate() {
            self.requests.entry(item.handle).or_insert_with(|| {
                let mut new_entry = RequestEntry::new(num_pools);
                new_entry.reserved_len = item.prev_seq_len;
                new_entry
            });

            // 1. Allocate incremental paged storage.
            for &(s_idx, start_lp, add) in &page_adds_per_item[idx] {
                for offset in 0..add {
                    let phys = self.alloc_paged_page(s_idx);
                    if let Some(req) = self.requests.get_mut(&item.handle) {
                        req.paged_pages[s_idx].push(phys);
                    }
                    if Some(s_idx) == self.primary_paged_idx {
                        page_deltas.push(PageDelta {
                            slot: item.handle.slot,
                            logical_page: start_lp + offset,
                            physical_page: phys,
                        });
                    }
                }
            }

            // 2. Allocate fixed slots for newly admitted entries and emit reset/restore StateOps.
            for s_idx in 0..num_pools {
                if !self.pools[s_idx].as_fixed().is_some() {
                    continue;
                }
                let already_owns = self.requests[&item.handle].fixed_slots[s_idx].is_some();
                if already_owns {
                    continue;
                }
                let state_id = self.pools[s_idx].spec().id;
                let slot = {
                    let fixed = self.pools[s_idx].as_fixed_mut().expect("fixed pool");
                    let slot = fixed.free_slots.pop().expect("pre-checked free slot");
                    fixed.slot_owners[slot as usize] = Some(item.handle);
                    slot
                };
                let restore_ckpt = self.requests[&item.handle]
                    .restore_pins
                    .iter()
                    .find_map(|&(pin_s, ckpt)| if pin_s == s_idx { Some(ckpt) } else { None });
                if let Some(req) = self.requests.get_mut(&item.handle) {
                    req.fixed_slots[s_idx] = Some(slot);
                }
                if let Some(ckpt_slot) = restore_ckpt {
                    state_ops.push(StateOp {
                        code: STATE_OP_BIND_SLOT,
                        slot: item.handle.slot,
                        arg: pack_state_op_arg(state_id, slot),
                    });
                    state_ops.push(StateOp {
                        code: STATE_OP_RESTORE_CKPT,
                        slot: item.handle.slot,
                        arg: pack_state_op_arg(state_id, ckpt_slot),
                    });
                } else {
                    state_ops.push(StateOp {
                        code: STATE_OP_RESET,
                        slot: item.handle.slot,
                        arg: pack_state_op_arg(state_id, slot),
                    });
                }
            }

            // 3. Emit optional checkpoint-save ops when landing on aligned ckpt_stride boundaries.
            if item.new_seq_len > item.prev_seq_len {
                let save_candidates: Vec<usize> = (0..num_pools)
                    .filter(|&s_idx| {
                        let Some(fixed) = self.pools[s_idx].as_fixed() else {
                            return false;
                        };
                        fixed.spec.prefix == PrefixReusePolicy::CheckpointBoundary
                            && fixed.ckpt_slots > 0
                            && fixed
                                .spec
                                .ckpt_stride
                                .is_some_and(|stride| item.new_seq_len.is_multiple_of(stride))
                    })
                    .collect();

                if !save_candidates.is_empty()
                    && save_candidates.iter().all(|&s_idx| {
                        self.pools[s_idx]
                            .as_fixed()
                            .is_some_and(FixedSlotPool::can_obtain_ckpt_slot)
                    })
                {
                    for s_idx in save_candidates {
                        if let Some(ckpt_slot) = self.alloc_ckpt_slot(s_idx) {
                            let state_id = self.pools[s_idx].spec().id;
                            if let Some(req) = self.requests.get_mut(&item.handle) {
                                req.pending_ckpts.push((s_idx, ckpt_slot, item.new_seq_len));
                            }
                            state_ops.push(StateOp {
                                code: STATE_OP_SAVE_CKPT,
                                slot: item.handle.slot,
                                arg: pack_state_op_arg(state_id, ckpt_slot),
                            });
                        }
                    }
                }
            }

            if let Some(req) = self.requests.get_mut(&item.handle) {
                req.reserved_len = req.reserved_len.max(item.new_seq_len);
            }
        }

        Ok(StepCachePlan {
            page_deltas,
            state_ops,
        })
    }

    fn rollback_step(&mut self, items: &[StepReserveItem], plan: &StepCachePlan) {
        // 1. Roll back primary paged deltas allocated during reserve_step (never bind_prefix pages).
        if let Some(p_idx) = self.primary_paged_idx {
            for delta in plan.page_deltas.iter().rev() {
                let Some(item) = items.iter().find(|i| i.handle.slot == delta.slot) else {
                    continue;
                };
                let Some(req) = self.requests.get_mut(&item.handle) else {
                    continue;
                };
                let bound_floor = req.bound_prefix_pages[p_idx] as usize;
                if (delta.logical_page as usize) < bound_floor {
                    continue;
                }
                if req.paged_pages[p_idx].last() == Some(&delta.physical_page)
                    && req.paged_pages[p_idx].len() == (delta.logical_page as usize) + 1
                {
                    req.paged_pages[p_idx].pop();
                    if let Some(paged) = self.pools[p_idx].as_paged_mut() {
                        paged.dec_ref(delta.physical_page);
                    }
                }
            }
        }

        // 2. Roll back any secondary paged pools beyond old_pages / bound_prefix_pages.
        for item in items {
            let Some(req) = self.requests.get_mut(&item.handle) else {
                continue;
            };
            for s_idx in 0..self.pools.len() {
                if Some(s_idx) == self.primary_paged_idx {
                    continue;
                }
                let Some(paged) = self.pools[s_idx].as_paged() else {
                    continue;
                };
                let keep_len = (Self::required_pages_for_len(paged, item.prev_seq_len) as usize)
                    .max(req.bound_prefix_pages[s_idx] as usize);
                while req.paged_pages[s_idx].len() > keep_len {
                    let phys = req.paged_pages[s_idx].pop().expect("len > keep_len");
                    if let Some(p_mut) = self.pools[s_idx].as_paged_mut() {
                        p_mut.dec_ref(phys);
                    }
                }
            }
        }

        // 3. Roll back FixedSlot allocations and uncommitted SaveCkpt reservations emitted in plan.state_ops.
        for op in &plan.state_ops {
            let Some(item) = items.iter().find(|i| i.handle.slot == op.slot) else {
                continue;
            };
            let (state_id, slot_or_ckpt) = unpack_state_op_arg(op.arg);
            let Some(&s_idx) = self.state_index.get(&state_id) else {
                continue;
            };
            match op.code {
                STATE_OP_RESET | STATE_OP_BIND_SLOT => {
                    if let Some(req) = self.requests.get_mut(&item.handle) {
                        if let Some(owned_slot) = req.fixed_slots[s_idx].take() {
                            if let Some(fixed) = self.pools[s_idx].as_fixed_mut() {
                                fixed.slot_owners[owned_slot as usize] = None;
                                fixed.free_slots.push(owned_slot);
                            }
                        }
                    }
                }
                STATE_OP_RESTORE_CKPT => {}
                STATE_OP_SAVE_CKPT => {
                    if let Some(req) = self.requests.get_mut(&item.handle) {
                        if let Some(pos) = req
                            .pending_ckpts
                            .iter()
                            .position(|&(ps, ck, _)| ps == s_idx && ck == u32::from(slot_or_ckpt))
                        {
                            req.pending_ckpts.remove(pos);
                            if let Some(fixed) = self.pools[s_idx].as_fixed_mut() {
                                fixed.free_ckpt_slots.push(u32::from(slot_or_ckpt));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // 4. Restore reserved_len and drop any temporary request entries created inside reserve_step.
        for item in items {
            let remove_empty = if let Some(req) = self.requests.get_mut(&item.handle) {
                req.reserved_len = req.reserved_len.min(item.prev_seq_len);
                req.tokens.is_empty()
                    && req.paged_pages.iter().all(Vec::is_empty)
                    && req.fixed_slots.iter().all(Option::is_none)
                    && req.restore_pins.is_empty()
                    && req.pending_ckpts.is_empty()
            } else {
                false
            };
            if remove_empty {
                self.requests.remove(&item.handle);
            }
        }
    }

    fn commit_step(&mut self, handle: SlotHandle, committed_len: u32, step_tokens: &[u32]) {
        CacheManager::commit_step(self, handle, committed_len, step_tokens);
    }

    fn release_request(&mut self, handle: SlotHandle) {
        CacheManager::release_request(self, handle);
    }
}
