//! Cache-local radix tree core (`NodeArena` + `CompactChildren` + `EvictionHeap`).
//!
//! Inspired by SGLang's `UnifiedTreeCore`: keeps all tree topology, token
//! matching, edge splitting, reference locking, and priority/LRU eviction inside
//! contiguous Rust memory without model- or backend-specific dependencies.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

const INLINE_CHILD_CAP: usize = 4;

/// Compact 32-bit handle indexing into `NodeArena`.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NodeId(pub u32);

const _: () = {
    assert!(core::mem::size_of::<NodeId>() == 4);
};

impl NodeId {
    /// Root node ID (`0`).
    pub const ROOT: Self = Self(0);
    /// Sentinel representing an absent node (`u32::MAX`).
    pub const NONE: Self = Self(u32::MAX);

    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == Self::NONE.0
    }

    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Inline-first child edge map: zero heap allocation for leaves and <=4-way branches.
#[derive(Debug, Clone)]
pub enum CompactChildren {
    Inline {
        entries: [(u32, NodeId); INLINE_CHILD_CAP],
        len: u8,
    },
    Spilled(HashMap<u32, NodeId>),
}

impl Default for CompactChildren {
    fn default() -> Self {
        Self::new()
    }
}

impl CompactChildren {
    #[must_use]
    pub const fn new() -> Self {
        Self::Inline {
            entries: [(0, NodeId::NONE); INLINE_CHILD_CAP],
            len: 0,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len as usize,
            Self::Spilled(map) => map.len(),
        }
    }

    #[must_use]
    pub const fn is_inline(&self) -> bool {
        matches!(self, Self::Inline { .. })
    }

    #[must_use]
    pub fn get(&self, token: u32) -> Option<NodeId> {
        match self {
            Self::Inline { entries, len } => entries[..*len as usize]
                .iter()
                .find(|(k, _)| *k == token)
                .map(|(_, id)| *id),
            Self::Spilled(map) => map.get(&token).copied(),
        }
    }

    pub fn insert(&mut self, token: u32, id: NodeId) -> Option<NodeId> {
        match self {
            Self::Inline { entries, len } => {
                let n = *len as usize;
                for (k, v) in &mut entries[..n] {
                    if *k == token {
                        let prev = *v;
                        *v = id;
                        return Some(prev);
                    }
                }
                if n < INLINE_CHILD_CAP {
                    entries[n] = (token, id);
                    *len += 1;
                    return None;
                }
                let mut map = HashMap::with_capacity(INLINE_CHILD_CAP + 4);
                for &(k, v) in &entries[..n] {
                    map.insert(k, v);
                }
                map.insert(token, id);
                *self = Self::Spilled(map);
                None
            }
            Self::Spilled(map) => map.insert(token, id),
        }
    }

    pub fn remove(&mut self, token: u32) -> Option<NodeId> {
        match self {
            Self::Inline { entries, len } => {
                let n = *len as usize;
                let pos = entries[..n].iter().position(|(k, _)| *k == token)?;
                let removed = entries[pos].1;
                let last = n - 1;
                if pos != last {
                    entries[pos] = entries[last];
                }
                entries[last] = (0, NodeId::NONE);
                *len -= 1;
                Some(removed)
            }
            Self::Spilled(map) => map.remove(&token),
        }
    }

    pub fn values(&self) -> CompactChildValues<'_> {
        match self {
            Self::Inline { entries, len } => {
                CompactChildValues::Inline(entries[..*len as usize].iter())
            }
            Self::Spilled(map) => CompactChildValues::Spilled(map.values()),
        }
    }

    pub fn drain_values(&mut self) -> Vec<NodeId> {
        match self {
            Self::Inline { entries, len } => {
                let n = *len as usize;
                let out: Vec<NodeId> = entries[..n].iter().map(|(_, id)| *id).collect();
                *entries = [(0, NodeId::NONE); INLINE_CHILD_CAP];
                *len = 0;
                out
            }
            Self::Spilled(map) => map.drain().map(|(_, id)| id).collect(),
        }
    }
}

/// Iterator over child `NodeId`s stored inside `CompactChildren`.
pub enum CompactChildValues<'a> {
    Inline(std::slice::Iter<'a, (u32, NodeId)>),
    Spilled(std::collections::hash_map::Values<'a, u32, NodeId>),
}

impl Iterator for CompactChildValues<'_> {
    type Item = NodeId;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Inline(it) => it.next().map(|(_, id)| *id),
            Self::Spilled(it) => it.next().copied(),
        }
    }
}

/// Contiguous arena node storing topology, locking/priority metadata, and caller payload `P`.
#[derive(Debug, Clone)]
pub struct TreeNode<P> {
    pub parent: NodeId,
    pub start_depth: u32,
    pub depth: u32,
    pub lock_ref: u32,
    pub priority: u8,
    pub last_access_tick: u64,
    pub edge_tokens: Vec<u32>,
    pub children: CompactChildren,
    pub payload: P,
    in_heap: bool,
}

impl<P> TreeNode<P> {
    #[must_use]
    pub const fn new(
        parent: NodeId,
        start_depth: u32,
        depth: u32,
        edge_tokens: Vec<u32>,
        payload: P,
        tick: u64,
    ) -> Self {
        Self {
            parent,
            start_depth,
            depth,
            lock_ref: 0,
            priority: 0,
            last_access_tick: tick,
            edge_tokens,
            children: CompactChildren::new(),
            payload,
            in_heap: false,
        }
    }
}

#[derive(Debug)]
enum ArenaSlot<P> {
    Occupied(TreeNode<P>),
    Vacant { next_free: u32 },
}

/// Contiguous node pool with an intrusive freelist (no separate free-ID vector).
#[derive(Debug)]
pub struct NodeArena<P> {
    slots: Vec<ArenaSlot<P>>,
    free_head: u32,
    live_count: usize,
}

impl<P> NodeArena<P> {
    #[must_use]
    pub fn new(root: TreeNode<P>) -> Self {
        Self {
            slots: vec![ArenaSlot::Occupied(root)],
            free_head: NodeId::NONE.0,
            live_count: 1,
        }
    }

    pub fn alloc(&mut self, node: TreeNode<P>) -> NodeId {
        self.live_count += 1;
        if self.free_head != NodeId::NONE.0 {
            let idx = self.free_head as usize;
            let next_free = match &self.slots[idx] {
                ArenaSlot::Vacant { next_free } => *next_free,
                ArenaSlot::Occupied(_) => unreachable!("freelist head must point to vacant slot"),
            };
            self.free_head = next_free;
            self.slots[idx] = ArenaSlot::Occupied(node);
            NodeId(idx as u32)
        } else {
            let idx = u32::try_from(self.slots.len()).expect("NodeArena exceeded u32::MAX slots");
            assert!(idx < u32::MAX, "NodeArena exhausted NodeId::NONE sentinel");
            self.slots.push(ArenaSlot::Occupied(node));
            NodeId(idx)
        }
    }

    pub fn free(&mut self, id: NodeId) -> TreeNode<P> {
        assert_ne!(id, NodeId::ROOT, "cannot free root node");
        let idx = id.index();
        let next_free = self.free_head;
        let prev = std::mem::replace(&mut self.slots[idx], ArenaSlot::Vacant { next_free });
        match prev {
            ArenaSlot::Occupied(node) => {
                self.free_head = id.0;
                self.live_count -= 1;
                node
            }
            ArenaSlot::Vacant { .. } => panic!("double free of NodeId({})", id.0),
        }
    }

    #[must_use]
    pub fn get(&self, id: NodeId) -> Option<&TreeNode<P>> {
        if id.is_none() {
            return None;
        }
        match self.slots.get(id.index()) {
            Some(ArenaSlot::Occupied(node)) => Some(node),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut TreeNode<P>> {
        if id.is_none() {
            return None;
        }
        match self.slots.get_mut(id.index()) {
            Some(ArenaSlot::Occupied(node)) => Some(node),
            _ => None,
        }
    }

    #[must_use]
    pub fn node(&self, id: NodeId) -> &TreeNode<P> {
        self.get(id).expect("valid radix node")
    }

    #[must_use]
    pub fn node_mut(&mut self, id: NodeId) -> &mut TreeNode<P> {
        self.get_mut(id).expect("valid radix node")
    }

    #[must_use]
    pub const fn live_nodes(&self) -> usize {
        self.live_count
    }

    #[must_use]
    pub fn capacity_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn iter_occupied(&self) -> impl Iterator<Item = (NodeId, &TreeNode<P>)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| match slot {
                ArenaSlot::Occupied(node) => Some((NodeId(idx as u32), node)),
                ArenaSlot::Vacant { .. } => None,
            })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct EvictEntry {
    priority: u8,
    last_access_tick: u64,
    node_id: NodeId,
}

impl Ord for EvictEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.priority, self.last_access_tick, self.node_id).cmp(&(
            other.priority,
            other.last_access_tick,
            other.node_id,
        ))
    }
}

impl PartialOrd for EvictEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Native min-heap ordering evictable leaves by `(priority ASC, last_access_tick ASC)`.
#[derive(Debug, Default)]
struct EvictionHeap {
    heap: BinaryHeap<Reverse<EvictEntry>>,
}

impl EvictionHeap {
    fn push_leaf<P>(&mut self, arena: &mut NodeArena<P>, id: NodeId) {
        if id == NodeId::ROOT {
            return;
        }
        let Some(node) = arena.get_mut(id) else {
            return;
        };
        if !node.children.is_empty() || node.lock_ref > 0 || node.in_heap {
            return;
        }
        node.in_heap = true;
        self.heap.push(Reverse(EvictEntry {
            priority: node.priority,
            last_access_tick: node.last_access_tick,
            node_id: id,
        }));
    }

    fn force_push_priority<P>(&mut self, arena: &mut NodeArena<P>, id: NodeId) {
        if id == NodeId::ROOT {
            return;
        }
        let Some(node) = arena.get_mut(id) else {
            return;
        };
        if !node.children.is_empty() || node.lock_ref > 0 {
            return;
        }
        node.in_heap = true;
        self.heap.push(Reverse(EvictEntry {
            priority: node.priority,
            last_access_tick: node.last_access_tick,
            node_id: id,
        }));
    }

    fn pop_next_valid<P>(&mut self, arena: &mut NodeArena<P>) -> Option<(NodeId, u8, u64)> {
        while let Some(Reverse(entry)) = self.heap.pop() {
            let id = entry.node_id;
            if id == NodeId::ROOT {
                continue;
            }
            let Some(node) = arena.get_mut(id) else {
                continue;
            };
            if !node.children.is_empty() || node.lock_ref > 0 {
                node.in_heap = false;
                continue;
            }
            if entry.priority != node.priority || entry.last_access_tick != node.last_access_tick {
                // Node was touched or reprioritized in O(1); re-enqueue with up-to-date key.
                node.in_heap = true;
                self.heap.push(Reverse(EvictEntry {
                    priority: node.priority,
                    last_access_tick: node.last_access_tick,
                    node_id: id,
                }));
                continue;
            }
            node.in_heap = false;
            return Some((id, entry.priority, entry.last_access_tick));
        }
        None
    }
}

/// Unified cache-local radix tree core managing topology, splits, locking, and LRU/priority eviction.
#[derive(Debug)]
pub struct UnifiedTreeCore<P> {
    arena: NodeArena<P>,
    eviction_heap: EvictionHeap,
    tick: u64,
}

impl<P> UnifiedTreeCore<P> {
    #[must_use]
    pub fn new(root_payload: P) -> Self {
        let root = TreeNode::new(NodeId::NONE, 0, 0, Vec::new(), root_payload, 0);
        Self {
            arena: NodeArena::new(root),
            eviction_heap: EvictionHeap::default(),
            tick: 1,
        }
    }

    pub fn next_tick(&mut self) -> u64 {
        let t = self.tick;
        self.tick = self.tick.wrapping_add(1);
        t
    }

    #[must_use]
    pub const fn arena(&self) -> &NodeArena<P> {
        &self.arena
    }

    #[must_use]
    pub fn arena_mut(&mut self) -> &mut NodeArena<P> {
        &mut self.arena
    }

    #[must_use]
    pub fn node(&self, id: NodeId) -> &TreeNode<P> {
        self.arena.node(id)
    }

    #[must_use]
    pub fn node_mut(&mut self, id: NodeId) -> &mut TreeNode<P> {
        self.arena.node_mut(id)
    }

    /// Walks the longest matching prefix of `tokens`, returning `(matched_tokens, path)`
    /// where each item is `(node_id, matched_end_depth)`.
    #[must_use]
    pub fn match_prefix(&self, tokens: &[u32]) -> (u32, Vec<(NodeId, u32)>) {
        let mut cur = NodeId::ROOT;
        let mut pos: u32 = 0;
        let mut path = Vec::new();

        while (pos as usize) < tokens.len() {
            let first = tokens[pos as usize];
            let Some(child_id) = self.arena.node(cur).children.get(first) else {
                break;
            };
            let child = self.arena.node(child_id);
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

    /// Ensures a radix path covering `tokens` exists (splitting divergent edges via `on_split`),
    /// returning the ordered node IDs from root-child down to the node ending at `tokens.len()`.
    ///
    /// `on_split(&mut child_payload, split_depth, mid_id, child_id) -> mid_payload`
    pub fn ensure_path<F>(&mut self, tokens: &[u32], mut on_split: F) -> Vec<NodeId>
    where
        F: FnMut(&mut P, u32, NodeId, NodeId) -> P,
    {
        if tokens.is_empty() {
            return Vec::new();
        }
        let tick = self.next_tick();
        let mut cur = NodeId::ROOT;
        let mut pos: u32 = 0;
        let mut path = Vec::new();

        while (pos as usize) < tokens.len() {
            let first = tokens[pos as usize];
            let child_opt = self.arena.node(cur).children.get(first);

            match child_opt {
                Some(child_id) => {
                    let (start_depth, edge_len, common) = {
                        let child = self.arena.node(child_id);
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
                        let mid_id = self.split_node(child_id, split_depth, tick, &mut on_split);
                        path.push(mid_id);
                        pos = split_depth;
                        cur = mid_id;
                    }
                }
                None => {
                    // Extend leaf in-place when `cur` is a non-root childless leaf;
                    // otherwise attach a new leaf child.
                    let can_extend =
                        cur != NodeId::ROOT && self.arena.node(cur).children.is_empty();
                    if can_extend {
                        let n = self.arena.node_mut(cur);
                        n.edge_tokens.extend_from_slice(&tokens[pos as usize..]);
                        n.depth = tokens.len() as u32;
                        n.last_access_tick = tick;
                        self.eviction_heap.push_leaf(&mut self.arena, cur);
                        break;
                    }

                    // Placeholder leaf allocation uses `tokens` suffix; `on_leaf` isn't needed
                    // since callers populate payload via the returned `path`.
                    let _ = self.arena.node(cur).priority;
                    let leaf_node_id = self.alloc_leaf_with_default(
                        cur,
                        pos,
                        tokens.len() as u32,
                        tokens[pos as usize..].to_vec(),
                        tick,
                        &mut on_split,
                    );
                    self.arena
                        .node_mut(cur)
                        .children
                        .insert(first, leaf_node_id);
                    self.eviction_heap.push_leaf(&mut self.arena, leaf_node_id);
                    path.push(leaf_node_id);
                    break;
                }
            }
        }

        path
    }

    fn alloc_leaf_with_default<F>(
        &mut self,
        parent: NodeId,
        start_depth: u32,
        depth: u32,
        edge_tokens: Vec<u32>,
        tick: u64,
        on_split: &mut F,
    ) -> NodeId
    where
        F: FnMut(&mut P, u32, NodeId, NodeId) -> P,
    {
        // Obtain an empty payload via `on_split` on root at split_depth=0 so `P` need not implement `Default`.
        let payload = {
            let root_payload = &mut self.arena.node_mut(NodeId::ROOT).payload;
            on_split(root_payload, 0, NodeId::NONE, NodeId::NONE)
        };
        self.arena.alloc(TreeNode::new(
            parent,
            start_depth,
            depth,
            edge_tokens,
            payload,
            tick,
        ))
    }

    fn split_node<F>(
        &mut self,
        child_id: NodeId,
        split_depth: u32,
        tick: u64,
        on_split: &mut F,
    ) -> NodeId
    where
        F: FnMut(&mut P, u32, NodeId, NodeId) -> P,
    {
        let (parent_id, old_start, prefix_tokens, first_prefix, first_suffix, suffix_tokens, prio) = {
            let child = self.arena.node(child_id);
            let prefix_len = (split_depth - child.start_depth) as usize;
            (
                child.parent,
                child.start_depth,
                child.edge_tokens[..prefix_len].to_vec(),
                child.edge_tokens[0],
                child.edge_tokens[prefix_len],
                child.edge_tokens[prefix_len..].to_vec(),
                child.priority,
            )
        };

        // Pre-allocate mid_id with a temporary payload from root so `on_split` receives the real `mid_id`.
        let temp_payload = {
            let root_payload = &mut self.arena.node_mut(NodeId::ROOT).payload;
            on_split(root_payload, 0, NodeId::NONE, NodeId::NONE)
        };
        let mut mid = TreeNode::new(
            parent_id,
            old_start,
            split_depth,
            prefix_tokens,
            temp_payload,
            tick,
        );
        mid.priority = prio;
        mid.children.insert(first_suffix, child_id);
        let mid_id = self.arena.alloc(mid);

        let mid_payload = {
            let child = self.arena.node_mut(child_id);
            child.edge_tokens = suffix_tokens;
            child.start_depth = split_depth;
            child.parent = mid_id;
            on_split(&mut child.payload, split_depth, mid_id, child_id)
        };
        self.arena.node_mut(mid_id).payload = mid_payload;
        self.arena
            .node_mut(parent_id)
            .children
            .insert(first_prefix, mid_id);
        mid_id
    }

    /// O(1) touch: updates `last_access_tick` without touching `BinaryHeap`.
    pub fn touch_node(&mut self, id: NodeId, tick: u64) {
        if id == NodeId::ROOT {
            return;
        }
        if let Some(n) = self.arena.get_mut(id) {
            n.last_access_tick = tick;
        }
    }

    pub fn touch_path(&mut self, path: &[NodeId], tick: u64) {
        for &id in path {
            self.touch_node(id, tick);
        }
    }

    pub fn inc_lock_ref(&mut self, path: &[NodeId]) {
        for &id in path {
            if id != NodeId::ROOT {
                if let Some(n) = self.arena.get_mut(id) {
                    n.lock_ref = n.lock_ref.saturating_add(1);
                }
            }
        }
    }

    pub fn dec_lock_ref(&mut self, path: &[NodeId]) {
        for &id in path {
            if id != NodeId::ROOT {
                let push_leaf = if let Some(n) = self.arena.get_mut(id) {
                    if n.lock_ref > 0 {
                        n.lock_ref -= 1;
                    }
                    n.lock_ref == 0 && n.children.is_empty()
                } else {
                    false
                };
                if push_leaf {
                    self.eviction_heap.push_leaf(&mut self.arena, id);
                }
            }
        }
    }

    pub fn set_priority(&mut self, id: NodeId, priority: u8) {
        if id == NodeId::ROOT {
            return;
        }
        let repush = if let Some(n) = self.arena.get_mut(id) {
            let prev = n.priority;
            n.priority = priority;
            priority < prev && n.children.is_empty() && n.lock_ref == 0
        } else {
            false
        };
        if repush {
            self.eviction_heap.force_push_priority(&mut self.arena, id);
        }
    }

    /// Pops the next unlocked leaf ordered by `(priority ASC, last_access_tick ASC)`
    /// without freeing it (`pop_evictable_leaf` removes it from heap until trimmed/re-pushed).
    pub fn pop_evictable_leaf(&mut self) -> Option<NodeId> {
        self.eviction_heap
            .pop_next_valid(&mut self.arena)
            .map(|(id, _, _)| id)
    }

    /// Iterates evictable leaves in `(priority ASC, last_access_tick ASC)` order;
    /// leaves for which `f` returns `None` remain queued in the heap.
    pub fn try_evict_leaf_with<T, F>(&mut self, mut f: F) -> Option<(NodeId, T)>
    where
        F: FnMut(&mut NodeArena<P>, NodeId, u64) -> Option<T>,
    {
        let mut skipped = Vec::new();
        let mut result = None;

        while let Some((leaf_id, _prio, tick)) = self.eviction_heap.pop_next_valid(&mut self.arena)
        {
            if let Some(val) = f(&mut self.arena, leaf_id, tick) {
                result = Some((leaf_id, val));
                break;
            }
            skipped.push(leaf_id);
        }

        for id in skipped {
            self.eviction_heap.push_leaf(&mut self.arena, id);
        }
        result
    }

    /// Re-enqueues `id` into `EvictionHeap` if it is an unlocked childless leaf.
    pub fn enqueue_leaf(&mut self, id: NodeId) {
        self.eviction_heap.push_leaf(&mut self.arena, id);
    }

    /// Trims unbacked trailing tokens on `leaf_id` or frees empty leaves upward.
    pub fn prune_upward<E, M>(&mut self, mut leaf_id: NodeId, mut is_empty: E, mut max_end_pos: M)
    where
        E: FnMut(&P) -> bool,
        M: FnMut(&P) -> u32,
    {
        while leaf_id != NodeId::ROOT {
            let (parent_id, first_tok, is_empty_leaf) = {
                let node = self.arena.node(leaf_id);
                let empty = node.children.is_empty() && is_empty(&node.payload);
                (node.parent, node.edge_tokens[0], empty)
            };

            if !is_empty_leaf {
                if self.arena.node(leaf_id).children.is_empty() {
                    let keep_depth = max_end_pos(&self.arena.node(leaf_id).payload);
                    let start = self.arena.node(leaf_id).start_depth;
                    if keep_depth > start {
                        let new_len = (keep_depth - start) as usize;
                        let n = self.arena.node_mut(leaf_id);
                        n.edge_tokens.truncate(new_len);
                        n.depth = keep_depth;
                        self.eviction_heap.push_leaf(&mut self.arena, leaf_id);
                    }
                }
                break;
            }

            self.arena.node_mut(parent_id).children.remove(first_tok);
            self.arena.free(leaf_id);

            if parent_id == NodeId::ROOT || !self.arena.node(parent_id).children.is_empty() {
                break;
            }
            let parent_keep = max_end_pos(&self.arena.node(parent_id).payload);
            let parent_start = self.arena.node(parent_id).start_depth;
            if parent_keep <= parent_start && is_empty(&self.arena.node(parent_id).payload) {
                leaf_id = parent_id;
            } else {
                if parent_keep > parent_start {
                    let new_len = (parent_keep - parent_start) as usize;
                    let p = self.arena.node_mut(parent_id);
                    p.edge_tokens.truncate(new_len);
                    p.depth = parent_keep;
                }
                self.eviction_heap.push_leaf(&mut self.arena, parent_id);
                break;
            }
        }
    }
}

#[must_use]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    let limit = a.len().min(b.len());
    let mut i = 0;
    while i < limit && a[i] == b[i] {
        i += 1;
    }
    i
}
