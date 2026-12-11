use super::mover::Mover;
use crate::connections::WiresByNode;
use crate::graph::LAYER_BOTTOM_GAP;
use crate::per_node::PerNode;
use crate::{Graph, NodeIndex, Placement};
use glam::IVec2;

pub(super) struct Snapshot {
	pub(super) positions: PerNode<IVec2>,
	pub(super) owners: PerNode<Option<NodeIndex>>,
	pub(super) shared: PerNode<bool>,
}

/// Where a node is to end up once a drag step has moved the nodes it moves.
#[derive(Clone, Copy, Debug)]
pub(super) enum Want {
	/// At this position, where the step moved it.
	At(IVec2),
	/// As far from where it was drawn as this dragged node carrying it moved.
	WithCarrier(NodeIndex),
	/// As far from where it was drawn as its owner moved if that owner is kept, or else where it was drawn.
	WithOwnerIfKept,
	/// Where it was drawn, unless it is a layer and the layer above it pushes it down.
	WhereItWas,
	/// As far from where it was drawn as the first of its readers that moved.
	WithReaders,
}

pub(super) struct Settling<'a> {
	pub(super) before: &'a Snapshot,
	pub(super) wants: PerNode<Option<Want>>,
	pub(super) kept: &'a PerNode<bool>,
}

impl Mover {
	pub(super) fn snapshot(&mut self) -> Snapshot {
		let layout = self.layout();
		Snapshot {
			positions: layout.positions.clone(),
			owners: layout.owners.clone(),
			shared: layout.shared.clone(),
		}
	}

	/// Places each node where it wants to be, readers before the nodes they feed. Each round places, against one layout, the nodes with no reader
	/// moved this round, directly or through other nodes, and leaves the rest for the next round. O(r × n) for r rounds, usually one or two.
	pub(super) fn settle(&mut self, settling: &Settling) {
		let Settling { before, wants, kept } = settling;
		let ranks = self.readers_first_ranks();
		let mut in_order: Vec<NodeIndex> = self.graph.node_indices().collect();
		in_order.sort_by_key(|node| ranks[*node]);

		let mut pending = PerNode::from_fn(&self.graph, |node| wants[node].is_some());
		for _ in 0..=self.graph.nodes.len() {
			let mut moved_or_waiting = PerNode::filled(&self.graph, false);
			let mut placements = Vec::new();

			let (graph, readers, layout) = self.parts();
			for &node in &in_order {
				if readers.of(graph, node).any(|wire| moved_or_waiting[wire.target]) {
					moved_or_waiting[node] = true;
					continue;
				}
				let Some(want) = wants[node].filter(|_| pending[node]) else { continue };
				pending[node] = false;

				let displacement_of = |other: NodeIndex| layout.positions[other] - before.positions[other];
				let target = before.positions[node]
					+ match want {
						Want::At(target) => target - before.positions[node],
						Want::WithCarrier(carrier) => displacement_of(carrier),
						Want::WithOwnerIfKept => before.owners[node].filter(|owner| kept[*owner]).map_or(IVec2::ZERO, displacement_of),
						Want::WhereItWas => IVec2::ZERO,
						Want::WithReaders => readers.of(graph, node).map(|wire| displacement_of(wire.target)).find(|shift| *shift != IVec2::ZERO).unwrap_or_default(),
					};
				if layout.positions[node] == target {
					continue;
				}

				let placement = match graph[node].placement {
					Placement::Absolute(_) => Placement::Absolute(target),
					Placement::Relative(_) => clear_of_the_layer_above(graph, readers, node, layout.owners[node], Placement::Relative(target - layout.anchors[node])),
				};
				if placement != graph[node].placement {
					placements.push((node, placement));
					moved_or_waiting[node] = true;
				}
			}

			if placements.is_empty() && !pending.iter().any(|pending| *pending) {
				return;
			}
			for (node, placement) in placements {
				self.set_placement(node, placement);
			}
		}
	}
}

/// Keeps a layer stacked below the layer owning it from being placed over that layer, pushing it down instead.
fn clear_of_the_layer_above(graph: &Graph, readers: &WiresByNode, node: NodeIndex, owner: Option<NodeIndex>, placement: Placement) -> Placement {
	let Placement::Relative(offset) = placement else { return placement };
	let layer_above = readers.of(graph, node).find(|wire| graph.feeds_stack(wire) && Some(wire.target) == owner).map(|wire| wire.target);
	let Some(layer_above) = layer_above.filter(|_| offset.x == 0 && graph[node].is_layer()) else {
		return placement;
	};

	let lowest_free_row = graph[layer_above].size.y + LAYER_BOTTOM_GAP;
	Placement::Relative(IVec2::new(0, offset.y.max(lowest_free_row)))
}
