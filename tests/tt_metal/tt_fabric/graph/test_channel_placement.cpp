// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Where a router's channels go in its buffer region, and the checks on it (graph/channel_placement.hpp).

#include "graph_test_support.hpp"

namespace tt::tt_fabric::graph {
namespace {

void expect_valid(
    const std::map<RouterKey, PlacedRouter>& layouts, const RouterBudget& budget, const ChannelInventory& inv) {
    const auto lookup = index_inventory(inv);
    for (const auto& [router, layout] : layouts) {
        const auto problems = validate(layout, budget, inv, lookup);
        EXPECT_TRUE(problems.empty()) << to_string(router) << ": " << (problems.empty() ? "" : problems[0]);
    }
}

// A valid layout to break: interior chip 5's E router (worker, forwarding from W, N and S, receiver)
struct Breakable {
    Lowered lowered;
    ChannelInventory inv;
    PlacedRouter layout;
};

Breakable breakable() {
    auto lowered = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    auto inv = build_inventory(lowered.graph, inventory_options(k2D));
    auto layout = place_all(inv).at(kSomeRouter);
    return Breakable{std::move(lowered), std::move(inv), std::move(layout)};
}

TEST(FabricChannelPlacement, EveryRouterOfAGalaxyMeshPlacesAndValidates) {
    const auto [ports, g, rules] = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
    const auto inv = build_inventory(g, inventory_options(k2D));
    const auto layouts = place_all(inv);
    EXPECT_EQ(layouts.size(), g.routers.size());
    expect_valid(layouts, kSmallBudget, inv);
    for (const auto& [router, layout] : layouts) {
        ASSERT_FALSE(layout.channels.empty());
        EXPECT_EQ(layout.channels.front().base, kSmallBudget.buffer_base);
        EXPECT_EQ(to_string(layout.channels.front().key), to_string(router) + "/vc0/worker");
        EXPECT_EQ(layout.channels.front().index, 0u);
    }
    // corner chip 0's E router: worker, forwarding from S, then the receiver, contiguous
    const auto& layout = layouts.at(RouterKey{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::E}, 0});
    ASSERT_EQ(layout.channels.size(), 3u);
    EXPECT_EQ(to_string(layout.channels[1].key), "m0.c0.E.p0/vc0/fwd<S");
    EXPECT_EQ(layout.channels[1].index, 1u);
    EXPECT_EQ(layout.channels[2].bank, PlacedChannel::Bank::Receiver);
    for (size_t i = 1; i < layout.channels.size(); ++i) {
        EXPECT_EQ(
            layout.channels[i].base,
            layout.channels[i - 1].base + layout.channels[i - 1].slots * kSmallBudget.slot_bytes);
    }
}

TEST(FabricChannelPlacement, TheValidatorChecksAddressingAndBounds) {
    const auto b = breakable();
    ASSERT_EQ(b.layout.channels.size(), 5u);
    ASSERT_TRUE(problems_of(b.layout, kSmallBudget, b.inv).empty());
    const auto broken = [&](const std::function<void(PlacedRouter&, RouterBudget&)>& edit, std::string_view text) {
        auto layout = b.layout;
        auto budget = kSmallBudget;
        edit(layout, budget);
        const auto problems = problems_of(layout, budget, b.inv);
        EXPECT_TRUE(mentions(problems, text)) << text << ": " << problems.size() << " other problems";
    };
    broken([](auto&, auto& budget) { budget.slot_bytes += 8; }, "slot size");
    broken([](auto& l, auto&) { l.channels[2].base += 8; }, "B aligned");
    broken([](auto& l, auto&) { l.channels[1].base = l.channels[0].base; }, "overlaps");
    broken(
        [](auto& l, auto& budget) { l.channels.back().base = budget.buffer_end - kSmallBudget.slot_bytes; },
        "outside the buffer region");
    broken([](auto& l, auto&) { l.channels[0].base -= 16; }, "outside the buffer region");
    broken([](auto& l, auto&) { l.channels[0].slots = 1; }, "outside [2, 127]");
    broken([](auto& l, auto&) { l.channels[4].slots = 128; }, "outside [2, 127]");
    // the last slot's address must fit 16 bits in 16 B units: a region reaching past 1 MiB
    const auto high = budget_of(4352, 81, 0xF0000);
    const auto far = place(allocate_routers(b.inv, depth_needs(b.inv, kMeshTargets), 81).at(kSomeRouter), b.inv, high);
    EXPECT_TRUE(mentions(problems_of(far, high, b.inv), "does not fit 16 bits"));
}

TEST(FabricChannelPlacement, TheValidatorChecksProtocolCeilingsAndBanks) {
    const auto b = breakable();
    const auto broken = [&](const std::function<void(PlacedRouter&)>& edit, std::string_view text) {
        auto layout = b.layout;
        edit(layout);
        const auto problems = problems_of(layout, kSmallBudget, b.inv);
        EXPECT_TRUE(mentions(problems, text)) << text << ": " << problems.size() << " other problems";
    };
    broken(
        [](auto& l) { std::swap(l.channels[0].index, l.channels[1].index); }, "vc0/worker is at sender index 1, not 0");
    // two forwarding senders trade indices, off the order E, W, N, S
    ASSERT_EQ(to_string(b.layout.channels[1].key), "m0.c5.E.p0/vc0/fwd<W");
    broken(
        [](auto& l) { std::swap(l.channels[1].index, l.channels[2].index); },
        "m0.c5.E.p0/vc0/fwd<W is at sender index 2, not 1");
    broken(
        [](auto& l) {
            const auto sender = l.channels[1];
            l.channels.insert(l.channels.end(), kMaxSenderPositions, sender);
        },
        "takes sender position 16");
    broken(
        [](auto& l) {
            l.channels[1].vc = 3;
            l.channels[1].key.vc = 3;
        },
        "VC ids 0..2");
    broken([](auto& l) { l.channels[4].index = 1; }, "not its wire position");
    broken([](auto& l) { l.channels[4].bank = PlacedChannel::Bank::LocalQueue; }, "another role's bank");
}

TEST(FabricChannelPlacement, TheValidatorCountsDownstreamEntriesPerBank) {
    // a receiver on chip 0's E router (plane 0) forwarding into senders of other routers on its chip, each given as
    // (direction, plane, origin), plus one on another chip, which is no entry. Two banks of 4: the VC's own (plane 0)
    // and, on VC2 only, the inter-domain scatter bank (another plane: router_downstream.hpp vc2_scatter).
    using Entry = std::tuple<RoutingDirection, uint32_t, RoutingDirection>;
    const auto with_entries = [](uint32_t vc, const std::vector<Entry>& entries) {
        ChannelInventory inv;
        const RouterKey e{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::E}, 0};
        ChannelFacts rx{.key = {.router = e, .vc = vc, .role = ChannelRole::Receiver}, .channel = 0};
        ChannelFacts worker{
            .key = {.router = e, .vc = 0, .role = ChannelRole::Injection, .endpoint = InjectionEndpoint::Worker},
            .channel = 1};
        inv.channels = {rx, worker};
        auto all = entries;
        all.emplace_back(RoutingDirection::W, 0, RoutingDirection::E);  // on chip 1 below: no entry
        for (size_t i = 0; i < all.size(); ++i) {
            const bool other_chip = i + 1 == all.size();
            const auto& [d, plane, origin] = all[i];
            const RouterKey r{FabricNodeId(MeshId{0}, other_chip ? 1 : 0), PortDirection{d}, plane};
            ChannelFacts fwd{
                .key = {.router = r, .vc = vc, .role = ChannelRole::Forwarding, .origin = PortDirection{origin}},
                .channel = static_cast<ChannelIndex>(2 + i)};
            inv.channels[0].downstream.push_back(fwd.channel);
            inv.channels.push_back(fwd);
        }
        std::sort(inv.channels.begin(), inv.channels.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
        for (size_t i = 0; i < inv.channels.size(); ++i) {
            inv.index.emplace(inv.channels[i].key, i);
        }
        inv.wire.by_vc[vc] = vc == 0 ? 0 : 1;
        const auto layout = place(
            RouterAllocation{
                .router = e,
                .channels =
                    {AllocatedChannel{.key = worker.key, .slots = 8}, AllocatedChannel{.key = rx.key, .slots = 8}}},
            inv,
            kSmallBudget);
        EXPECT_EQ(downstream_entries(inv, index_inventory(inv), rx.key).at(vc).size(), entries.size());
        return problems_of(layout, kSmallBudget, inv);
    };
    using D = RoutingDirection;
    const std::vector<Entry> four{{D::W, 0, D::E}, {D::N, 0, D::E}, {D::S, 0, D::E}, {D::Z, 0, D::E}};
    auto five = four;
    five.emplace_back(D::W, 0, D::N);  // a second sender on the W router
    EXPECT_TRUE(with_entries(0, four).empty());
    EXPECT_TRUE(mentions(with_entries(0, five), "5 downstream entries on VC 0"));
    auto off_plane = four;
    off_plane.emplace_back(D::W, 1, D::E);
    EXPECT_TRUE(
        mentions(with_entries(0, off_plane), "1 downstream entries on another plane on VC 0 (only VC2 scatters)"));
    // VC2: a down-plane side's live receiver scatters onto the partner plane: 3 own and 3 scatter entries are legal
    // (a half Galaxy with one plane down), 5 scatter entries are not
    std::vector<Entry> scatter{
        {D::W, 0, D::E}, {D::N, 0, D::E}, {D::S, 0, D::E}, {D::W, 1, D::E}, {D::N, 1, D::E}, {D::S, 1, D::E}};
    EXPECT_TRUE(with_entries(2, scatter).empty());
    scatter.emplace_back(D::Z, 1, D::E);
    scatter.emplace_back(D::W, 2, D::E);
    EXPECT_TRUE(mentions(with_entries(2, scatter), "5 scatter entries on VC 2 (at most 4)"));
}

TEST(FabricChannelPlacement, TheValidatorChecksCoverage) {
    const auto b = breakable();
    const auto broken = [&](const std::function<void(PlacedRouter&)>& edit, std::string_view text) {
        auto layout = b.layout;
        edit(layout);
        const auto problems = problems_of(layout, kSmallBudget, b.inv);
        EXPECT_TRUE(mentions(problems, text)) << text << ": " << problems.size() << " other problems";
    };
    broken([](auto& l) { l.channels.erase(l.channels.begin() + 2); }, "placed 0 times");
    broken([](auto& l) { l.channels.push_back(l.channels[2]); }, "placed 2 times");
    broken(
        [&](auto& l) {
            auto foreign = l.channels[0];
            foreign.key = key_named(b.inv, "m0.c6.E.p0/vc0/worker");
            l.channels.push_back(foreign);
        },
        "not a storage channel this router owns");
    // a receiver nothing can reach, given slots: the down plane's VC2 receiver
    const auto lowered = lower_with_perimeter(chip0_north({true, false}));
    const auto inv = perimeter_inventory(lowered.graph);
    const RouterKey down{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 1};
    auto layout = place_all(inv).at(down);
    ASSERT_TRUE(problems_of(layout, kSmallBudget, inv).empty());
    layout.channels.back().slots -= 2;  // room for it: the channels have the whole region
    layout.channels.push_back(PlacedChannel{
        .key = key_named(inv, "m0.c0.N.p1/vc2/rx"),
        .bank = PlacedChannel::Bank::Receiver,
        .vc = 2,
        .index = *inv.wire.by_vc[2],
        .base = layout.channels.back().base + layout.channels.back().slots * kSmallBudget.slot_bytes,
        .slots = 2});
    const auto problems = problems_of(layout, kSmallBudget, inv);
    EXPECT_TRUE(mentions(problems, "m0.c0.N.p1/vc2/rx is placed but is not a storage channel"));
    EXPECT_EQ(problems.size(), 1u) << "everything else about it is legal";
}

// Chip 0's N side with three live links and VC1: plane 2's aux router relays its VC2 arrivals into a receive relay (a
// local queue) on plane 0's owner, whose own VC1 receiver holds no storage.
struct OwnerWithRelay {
    Lowered lowered;
    ChannelInventory inv;
    PlacedRouter layout;
};

OwnerWithRelay owner_with_relay() {
    auto lowered = lower_with_perimeter(chip0_north({true, true, true}), /*with_vc1=*/true);
    auto inv = perimeter_inventory(lowered.graph);
    auto layout = place_all(inv).at(kRelayOwner);
    return OwnerWithRelay{std::move(lowered), std::move(inv), std::move(layout)};
}

PlacedChannel* local_queue(PlacedRouter& layout) {
    for (auto& p : layout.channels) {
        if (p.bank == PlacedChannel::Bank::LocalQueue) {
            return &p;
        }
    }
    return nullptr;
}

TEST(FabricChannelPlacement, TheValidatorChecksLocalQueueIndices) {
    const auto o = owner_with_relay();
    ASSERT_TRUE(problems_of(o.layout, kSmallBudget, o.inv).empty());
    auto moved = o.layout;
    auto* queue = local_queue(moved);
    ASSERT_NE(queue, nullptr);
    EXPECT_EQ(to_string(queue->key), "m0.c0.N.p0/vc2/receive_relay<m0.c0.N.p2");
    EXPECT_EQ(queue->index, 0u);
    queue->index = 1;
    EXPECT_THAT(
        problems_of(moved, kSmallBudget, o.inv),
        ElementsAre(HasSubstr("receive_relay<m0.c0.N.p2 is at local queue index 1, not 0")));

    // two queues on one router (a second feeder, plane 3, added to the inventory) go in key order
    auto inv = o.inv;
    auto extra = inv.at(queue->key);
    extra.key.feeder = RouterKey{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 3};
    extra.channel = static_cast<ChannelIndex>(inv.channels.size() + 1000);
    inv.channels.push_back(extra);
    std::sort(inv.channels.begin(), inv.channels.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    inv.index.clear();
    for (size_t i = 0; i < inv.channels.size(); ++i) {
        inv.index.emplace(inv.channels[i].key, i);
    }
    auto two = place_all(inv).at(kRelayOwner);
    EXPECT_THAT(problems_of(two, kSmallBudget, inv), IsEmpty());
    std::vector<PlacedChannel*> queues;
    for (auto& p : two.channels) {
        if (p.bank == PlacedChannel::Bank::LocalQueue) {
            queues.push_back(&p);
        }
    }
    ASSERT_EQ(queues.size(), 2u);
    EXPECT_EQ(queues[1]->key, extra.key);
    std::swap(queues[0]->index, queues[1]->index);
    EXPECT_THAT(
        problems_of(two, kSmallBudget, inv),
        ElementsAre(
            HasSubstr("m0.c0.N.p2 is at local queue index 1"), HasSubstr("m0.c0.N.p3 is at local queue index 0")));
}

TEST(FabricChannelPlacement, TheRegionStartIs32BAligned) {
    static_assert(kRegionAlignment == FabricEriscDatamoverConfig::buffer_alignment);
    const auto o = owner_with_relay();
    // both region boundaries and every base shifted by 16 B (each base stays 16 B aligned)
    auto shifted = kSmallBudget;
    shifted.buffer_base += 16;
    shifted.buffer_end += 16;
    auto layout = o.layout;
    for (auto& p : layout.channels) {
        p.base += 16;
    }
    const auto problems = problems_of(layout, shifted, o.inv);
    EXPECT_TRUE(mentions(problems, "buffer region start 0x20010 is not 32 B aligned"));
    EXPECT_EQ(problems.size(), 1u) << "everything else about it is legal";
    // and place() refuses such a budget
    const auto allocation = allocate_routers(o.inv, depth_needs(o.inv, kMeshTargets), 81).at(kRelayOwner);
    EXPECT_ANY_THROW(place(allocation, o.inv, shifted));
    auto odd_slot = kSmallBudget;
    odd_slot.slot_bytes += 8;
    EXPECT_ANY_THROW(place(allocation, o.inv, odd_slot));
}

// The definition of downstream_entries(), by a scan of the whole inventory (what the indexed form must reproduce)
std::map<uint32_t, std::vector<ChannelKey>> downstream_by_scan(const ChannelInventory& inv, const ChannelKey& rx) {
    const auto& facts = inv.at(rx);
    const std::set<ChannelIndex> downstream(facts.downstream.begin(), facts.downstream.end());
    std::map<uint32_t, std::vector<ChannelKey>> out;
    for (const auto& f : inv.channels) {
        // a receive relay's queue is a relay, not an entry
        if (downstream.contains(f.channel) && !(f.key.router == rx.router) && f.key.router.node == rx.router.node &&
            f.key.role != ChannelRole::ReceiveRelay) {
            out[f.key.vc].push_back(f.key);
        }
    }
    return out;
}

TEST(FabricChannelPlacement, IndexedDownstreamEntriesMatchAScan) {
    std::vector<std::pair<std::string, ChannelInventory>> fixtures;
    {
        const auto l = lower(metal_mgd("single_bh_galaxy_mesh_graph_descriptor.textproto"), k2D);
        fixtures.emplace_back("galaxy", build_inventory(l.graph, inventory_options(k2D)));
    }
    for (const auto& [name, up, vc1] :
         {std::make_tuple("down plane", std::vector<bool>{true, false}, false),
          std::make_tuple("relay owner", std::vector<bool>{true, true, true}, true),
          std::make_tuple("two aux", std::vector<bool>{true, true, true, true}, true)}) {
        const auto l = lower_with_perimeter(chip0_north(up), vc1);
        fixtures.emplace_back(name, perimeter_inventory(l.graph));
    }
    for (const auto& [name, inv] : fixtures) {
        const auto lookup = index_inventory(inv);
        size_t receivers = 0;
        size_t entries = 0;
        for (const auto& f : inv.channels) {
            if (f.key.role != ChannelRole::Receiver && f.key.role != ChannelRole::ReceiveRelay) {
                continue;
            }
            ++receivers;
            const auto indexed = downstream_entries(inv, lookup, f.key);
            EXPECT_EQ(indexed, downstream_by_scan(inv, f.key)) << name << ": " << to_string(f.key);
            for (const auto& [vc, keys] : indexed) {
                entries += keys.size();
            }
        }
        EXPECT_GT(receivers, 0u) << name;
        EXPECT_GT(entries, 0u) << name;
    }
    // a stale lookup is refused
    auto inv = fixtures[0].second;
    const auto lookup = index_inventory(inv);
    inv.channels.pop_back();
    EXPECT_ANY_THROW(downstream_entries(inv, lookup, inv.channels.front().key));
}

TEST(FabricChannelPlacement, ADownPlaneKeepsWirePositionsAndScatter) {
    const auto lowered = lower_with_perimeter(chip0_north({true, false}));
    const auto inv = perimeter_inventory(lowered.graph);
    const auto layouts = place_all(inv);
    expect_valid(layouts, kSmallBudget, inv);
    const auto all_up = lower_with_perimeter(chip0_north({true, true}));
    const auto up_inv = perimeter_inventory(all_up.graph);
    const auto up_layouts = place_all(up_inv);
    expect_valid(up_layouts, kSmallBudget, up_inv);
    ASSERT_EQ(inv.wire.by_vc, up_inv.wire.by_vc);

    // the down router: its VC2 receiver takes no bytes, and no other takes its position
    const RouterKey down{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, 1};
    const auto& d = layouts.at(down);
    EXPECT_EQ(placed(d, "m0.c0.N.p1/vc2/rx"), nullptr);
    for (const auto& p : d.channels) {
        EXPECT_EQ(p.bank, PlacedChannel::Bank::Sender) << to_string(p.key);
    }
    // every receiver anywhere sits at the same position as with every link up
    for (const auto& [router, layout] : layouts) {
        for (const auto& p : layout.channels) {
            if (p.bank == PlacedChannel::Bank::Receiver) {
                EXPECT_EQ(p.index, *inv.wire.by_vc[p.vc]) << to_string(p.key);
                if (const auto* up = placed(up_layouts.at(router), to_string(p.key))) {
                    EXPECT_EQ(up->index, p.index);
                }
            }
        }
    }
    // the live router's VC2 receiver keeps its scatter downstreams onto both planes, within the entry limit
    const auto live_rx = key_named(inv, "m0.c0.N.p0/vc2/rx");
    ASSERT_NE(placed(layouts.at(live_rx.router), "m0.c0.N.p0/vc2/rx"), nullptr);
    EXPECT_EQ(placed(layouts.at(live_rx.router), "m0.c0.N.p0/vc2/rx")->index, 1u);
    const auto entries = downstream_entries(inv, index_inventory(inv), live_rx);
    ASSERT_TRUE(entries.contains(2));
    std::set<uint32_t> planes_reached;
    for (const auto& [vc, keys] : entries) {
        EXPECT_LE(keys.size(), kMaxDownstreamPerVc);
        for (const auto& k : keys) {
            planes_reached.insert(k.router.plane);
        }
    }
    EXPECT_EQ(planes_reached, (std::set<uint32_t>{0, 1}));
    const auto up_entries = downstream_entries(up_inv, index_inventory(up_inv), live_rx);
    EXPECT_GT(entries.at(2).size(), up_entries.at(2).size()) << "the scatter adds the down plane's entries";
}

TEST(FabricChannelPlacement, APerimeterVc1ReceiverHoldsNoBytes) {
    const auto lowered = lower_with_perimeter(chip0_north({true, true}), /*with_vc1=*/true);
    const auto inv = perimeter_inventory(lowered.graph);
    const auto layouts = place_all(inv);
    expect_valid(layouts, kSmallBudget, inv);
    for (uint32_t plane : {0u, 1u}) {
        const RouterKey perimeter{FabricNodeId(MeshId{0}, 0), PortDirection{RoutingDirection::N}, plane};
        const auto& layout = layouts.at(perimeter);
        EXPECT_EQ(placed(layout, to_string(perimeter) + "/vc1/rx"), nullptr);
        size_t vc1_senders = 0;
        for (const auto& p : layout.channels) {
            EXPECT_FALSE(p.vc == 1 && p.bank != PlacedChannel::Bank::Sender) << to_string(p.key);
            if (p.vc == 1 && p.key.role == ChannelRole::Forwarding) {
                EXPECT_GE(p.slots, 2u);
                ++vc1_senders;
            }
        }
        EXPECT_GT(vc1_senders, 0u);
        const auto* vc2_rx = placed(layout, to_string(perimeter) + "/vc2/rx");
        ASSERT_NE(vc2_rx, nullptr);
        EXPECT_EQ(vc2_rx->index, 2u) << "VC1's position stays assigned, with no bytes";
    }
}

}  // namespace
}  // namespace tt::tt_fabric::graph
