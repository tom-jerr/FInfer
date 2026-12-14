use finfer_control::tree_core::{CompactChildren, NodeArena, NodeId, TreeNode, UnifiedTreeCore};

#[test]
fn node_arena_reuses_intrusive_freelist_without_growth() {
    assert_eq!(core::mem::size_of::<NodeId>(), 4);
    let mut arena = NodeArena::new(TreeNode::new(NodeId::NONE, 0, 0, Vec::new(), (), 0));
    assert_eq!(arena.live_nodes(), 1);

    let mut allocated = Vec::with_capacity(200);
    for cycle in 0..50u32 {
        allocated.clear();
        for i in 0..200u32 {
            let id = arena.alloc(TreeNode::new(
                NodeId::ROOT,
                i,
                i + 1,
                vec![cycle * 1000 + i],
                (),
                u64::from(cycle),
            ));
            allocated.push(id);
        }
        assert_eq!(arena.live_nodes(), 201);
        for id in &allocated {
            arena.free(*id);
        }
        assert_eq!(arena.live_nodes(), 1);
    }
    assert_eq!(arena.capacity_slots(), 201);
}

#[test]
fn compact_children_inline_and_spill_semantics() {
    let mut children = CompactChildren::new();
    assert!(children.is_empty());
    assert!(children.is_inline());

    for i in 0..4u32 {
        assert_eq!(children.insert(100 + i, NodeId(i + 1)), None);
        assert!(children.is_inline());
        assert_eq!(children.len(), (i + 1) as usize);
        assert_eq!(children.get(100 + i), Some(NodeId(i + 1)));
    }
    assert_eq!(children.insert(101, NodeId(99)), Some(NodeId(2)));
    assert!(children.is_inline());
    assert_eq!(children.get(101), Some(NodeId(99)));

    // 5th distinct child spills to map cleanly.
    assert_eq!(children.insert(104, NodeId(5)), None);
    assert!(!children.is_inline());
    assert_eq!(children.len(), 5);
    for (tok, expected) in [(100, 1), (101, 99), (102, 3), (103, 4), (104, 5)] {
        assert_eq!(children.get(tok), Some(NodeId(expected)));
    }

    assert_eq!(children.remove(102), Some(NodeId(3)));
    assert_eq!(children.get(102), None);
    assert_eq!(children.len(), 4);

    let mut vals: Vec<NodeId> = children.values().collect();
    vals.sort_unstable();
    assert_eq!(vals, vec![NodeId(1), NodeId(4), NodeId(5), NodeId(99)]);
}

#[test]
fn unified_tree_core_match_split_and_prune() {
    #[derive(Clone, Default)]
    struct Payload {
        blocks: Vec<u32>,
    }

    let mut tree = UnifiedTreeCore::new(Payload::default());
    let p1 = tree.ensure_path(&[1, 2, 3, 4], |_, _, _, _| Payload::default());
    assert_eq!(p1.len(), 1);
    tree.node_mut(p1[0]).payload.blocks = vec![2, 4];

    // Diverge at depth 2 -> splits p1[0] into mid(depth=2) + child(depth=4) + new leaf(depth=4).
    let p2 = tree.ensure_path(
        &[1, 2, 9, 10],
        |child_payload, split_depth, _mid_id, _child_id| {
            let split_idx = child_payload
                .blocks
                .partition_point(|&end_pos| end_pos <= split_depth);
            let moved = child_payload.blocks.drain(..split_idx).collect();
            Payload { blocks: moved }
        },
    );
    assert_eq!(p2.len(), 2);
    let mid_id = p2[0];
    let leaf2 = p2[1];
    assert_eq!(tree.node(mid_id).depth, 2);
    assert_eq!(tree.node(mid_id).payload.blocks, vec![2]);
    assert_eq!(tree.node(p1[0]).depth, 4);
    assert_eq!(tree.node(p1[0]).payload.blocks, vec![4]);

    let (matched, path) = tree.match_prefix(&[1, 2, 3, 4, 5]);
    assert_eq!(matched, 4);
    assert_eq!(path, vec![(mid_id, 2), (p1[0], 4)]);

    // Prune leaf2 (empty payload) -> removed cleanly; mid still has child p1[0].
    tree.prune_upward(
        leaf2,
        |p| p.blocks.is_empty(),
        |p| p.blocks.last().copied().unwrap_or(0),
    );
    assert_eq!(tree.arena().live_nodes(), 3);

    // Clear p1[0] and prune -> p1[0] removed, mid becomes childless leaf with block [2] (depth=2).
    tree.node_mut(p1[0]).payload.blocks.clear();
    tree.prune_upward(
        p1[0],
        |p| p.blocks.is_empty(),
        |p| p.blocks.last().copied().unwrap_or(0),
    );
    assert_eq!(tree.arena().live_nodes(), 2);
    assert!(tree.node(mid_id).children.is_empty());
    assert_eq!(tree.pop_evictable_leaf(), Some(mid_id));
}

#[test]
fn native_lru_and_priority_eviction_heap_with_lock_ref() {
    let mut tree = UnifiedTreeCore::new(());
    let a = tree.ensure_path(&[10, 11], |_, _, _, _| ())[0];
    let b = tree.ensure_path(&[20, 21], |_, _, _, _| ())[0];
    let c = tree.ensure_path(&[30, 31], |_, _, _, _| ())[0];

    // Touch a so tick order is b < c < a, while setting priorities: c(2), a(0), b(1).
    let t = tree.next_tick();
    tree.touch_path(&[a], t);
    tree.set_priority(a, 0);
    tree.set_priority(b, 1);
    tree.set_priority(c, 2);

    // Lock `a` so priority-0 `a` cannot be evicted yet -> `b` (priority 1) pops first.
    tree.inc_lock_ref(&[a]);
    assert_eq!(tree.pop_evictable_leaf(), Some(b));
    tree.prune_upward(b, |_| true, |_| 0);

    // Unlock `a` -> re-enqueued; pops ahead of priority-2 `c`!
    tree.dec_lock_ref(&[a]);
    assert_eq!(tree.pop_evictable_leaf(), Some(a));
    tree.prune_upward(a, |_| true, |_| 0);

    assert_eq!(tree.pop_evictable_leaf(), Some(c));
    tree.prune_upward(c, |_| true, |_| 0);
    assert_eq!(tree.pop_evictable_leaf(), None);
    assert_eq!(tree.arena().live_nodes(), 1);
}

#[test]
fn agentic_multi_branch_stress_1000_branches() {
    let mut tree = UnifiedTreeCore::new(0u32);
    let mut branches = Vec::with_capacity(1000);
    for i in 0..1000u32 {
        let mut tokens = vec![999u32; 32];
        tokens.extend_from_slice(&[i / 10, i % 10]);
        tokens.extend((0..30).map(|k| i * 100 + k));
        let path = tree.ensure_path(&tokens, |child_val, split_depth, _, _| {
            (*child_val).min(split_depth)
        });
        let leaf = *path.last().expect("non-empty path");
        tree.node_mut(leaf).payload = tokens.len() as u32;
        branches.push((tokens, path));
    }

    // Lock first 10 branches, touch next 20, verify locked are never evicted.
    for (_, path) in branches.iter().take(10) {
        tree.inc_lock_ref(path);
    }
    for (tokens, path) in branches.iter().skip(10).take(20) {
        let (matched, _) = tree.match_prefix(tokens);
        assert_eq!(matched as usize, tokens.len());
        let t = tree.next_tick();
        tree.touch_path(path, t);
    }

    let mut evicted = 0usize;
    while let Some(leaf) = tree.pop_evictable_leaf() {
        assert_eq!(tree.node(leaf).lock_ref, 0);
        tree.node_mut(leaf).payload = 0;
        tree.prune_upward(leaf, |p| *p == 0, |p| *p);
        evicted += 1;
    }
    assert!(evicted >= 990);

    for (_, path) in branches.iter().take(10) {
        tree.dec_lock_ref(path);
    }
    while let Some(leaf) = tree.pop_evictable_leaf() {
        tree.node_mut(leaf).payload = 0;
        tree.prune_upward(leaf, |p| *p == 0, |p| *p);
    }
    assert_eq!(tree.arena().live_nodes(), 1);
}
