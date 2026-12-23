// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_placement.hpp"

#include <algorithm>
#include <set>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::graph {

namespace placement_detail {  // named: the fabric library builds in unity batches

bool is_sender(ChannelRole role) {
    return role == ChannelRole::Injection || role == ChannelRole::Forwarding || role == ChannelRole::SendRelay;
}

PlacedChannel::Bank bank_of(ChannelRole role) {
    if (is_sender(role)) {
        return PlacedChannel::Bank::Sender;
    }
    return role == ChannelRole::Receiver ? PlacedChannel::Bank::Receiver : PlacedChannel::Bank::LocalQueue;
}

}  // namespace placement_detail

PlacedRouter place(const RouterAllocation& allocation, const ChannelInventory& inventory, const RouterBudget& budget) {
    TT_FATAL(budget.buffer_end >= budget.buffer_base, "fabric graph: buffer region ends before it starts");
    TT_FATAL(
        budget.buffer_base % kRegionAlignment == 0,
        "fabric graph: buffer region start {:#x} is not {} B aligned",
        budget.buffer_base,
        kRegionAlignment);
    TT_FATAL(
        budget.slot_bytes > 0 && budget.slot_bytes % kSlotAlignment == 0,
        "fabric graph: slot size {} B is not a positive multiple of {} B",
        budget.slot_bytes,
        kSlotAlignment);
    std::vector<PlacedChannel> senders;
    std::vector<PlacedChannel> receivers;
    std::vector<PlacedChannel> queues;
    for (const auto& c : allocation.channels) {
        TT_FATAL(c.key.router == allocation.router, "fabric graph: {} allocated on another router", to_string(c.key));
        TT_FATAL(inventory.contains(c.key), "fabric graph: {} is not in the inventory", to_string(c.key));
        PlacedChannel p{.key = c.key, .bank = placement_detail::bank_of(c.key.role), .vc = c.key.vc, .slots = c.slots};
        switch (p.bank) {
            case PlacedChannel::Bank::Sender: senders.push_back(p); break;
            case PlacedChannel::Bank::Receiver: {
                const auto position =
                    c.key.vc < inventory.wire.by_vc.size() ? inventory.wire.by_vc[c.key.vc] : std::optional<uint32_t>{};
                TT_FATAL(position.has_value(), "fabric graph: {} has no wire position", to_string(c.key));
                p.index = *position;
                receivers.push_back(p);
                break;
            }
            case PlacedChannel::Bank::LocalQueue: queues.push_back(p); break;
        }
    }
    // `allocation` has them in channel_order()
    std::stable_sort(senders.begin(), senders.end(), [](const auto& a, const auto& b) { return a.vc < b.vc; });
    std::map<uint32_t, uint32_t> next;
    for (auto& s : senders) {
        s.index = next[s.vc]++;
    }
    std::sort(receivers.begin(), receivers.end(), [](const auto& a, const auto& b) { return a.index < b.index; });
    std::sort(queues.begin(), queues.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    for (uint32_t i = 0; i < queues.size(); ++i) {
        queues[i].index = i;
    }

    PlacedRouter layout{.router = allocation.router};
    uint32_t base = budget.buffer_base;
    for (auto* bank : {&senders, &receivers, &queues}) {
        for (auto& p : *bank) {
            p.base = base;
            base += p.slots * budget.slot_bytes;
            layout.channels.push_back(p);
        }
    }
    return layout;
}

InventoryLookup index_inventory(const ChannelInventory& inventory) {
    InventoryLookup lookup{.size = inventory.channels.size()};
    lookup.by_channel.reserve(inventory.channels.size());
    for (size_t i = 0; i < inventory.channels.size(); ++i) {
        const auto& f = inventory.channels[i];
        lookup.by_router[f.key.router].push_back(i);
        const auto [it, fresh] = lookup.by_channel.emplace(f.channel, i);
        TT_FATAL(
            fresh,
            "fabric graph: {} and {} share channel index {}",
            to_string(inventory.channels[it->second].key),
            to_string(f.key),
            f.channel);
    }
    return lookup;
}

std::map<uint32_t, std::vector<ChannelKey>> downstream_entries(
    const ChannelInventory& inventory, const InventoryLookup& lookup, const ChannelKey& receiver) {
    TT_FATAL(lookup.size == inventory.channels.size(), "fabric graph: the inventory lookup is stale");
    const auto& rx = inventory.at(receiver);
    std::map<uint32_t, std::set<ChannelKey>> entries;  // a repeated edge is one entry
    for (const ChannelIndex d : rx.downstream) {
        const auto it = lookup.by_channel.find(d);
        if (it == lookup.by_channel.end()) {
            continue;
        }
        const auto& f = inventory.channels[it->second];
        // a receive relay's queue is fed as a relay, not as a downstream
        if (!(f.key.router == receiver.router) && f.key.router.node == receiver.router.node &&
            f.key.role != ChannelRole::ReceiveRelay) {
            entries[f.key.vc].insert(f.key);
        }
    }
    std::map<uint32_t, std::vector<ChannelKey>> out;
    for (auto& [vc, keys] : entries) {
        out[vc].assign(keys.begin(), keys.end());  // key order
    }
    return out;
}

std::vector<std::string> validate(
    const PlacedRouter& layout,
    const RouterBudget& budget,
    const ChannelInventory& inventory,
    const InventoryLookup& lookup) {
    TT_FATAL(lookup.size == inventory.channels.size(), "fabric graph: the inventory lookup is stale");
    std::vector<std::string> problems;
    const auto fail = [&](std::string message) { problems.push_back(to_string(layout.router) + ": " + message); };

    // ---- addresses
    if (budget.buffer_base % kRegionAlignment != 0) {
        fail(fmt::format("buffer region start {:#x} is not {} B aligned", budget.buffer_base, kRegionAlignment));
    }
    if (budget.slot_bytes == 0 || budget.slot_bytes % kSlotAlignment != 0) {
        fail(fmt::format("slot size {} B is not a positive multiple of {} B", budget.slot_bytes, kSlotAlignment));
    }
    const auto end_of = [&](const PlacedChannel& p) {
        return uint64_t{p.base} + uint64_t{p.slots} * budget.slot_bytes;
    };
    std::vector<const PlacedChannel*> by_base;
    for (const auto& p : layout.channels) {
        by_base.push_back(&p);
        const std::string id = to_string(p.key);
        if (p.slots < kMinChannelSlots || p.slots > kMaxChannelSlots) {
            fail(fmt::format("{} has {} slots, outside [{}, {}]", id, p.slots, kMinChannelSlots, kMaxChannelSlots));
        }
        if (p.base % kSlotAlignment != 0) {
            fail(fmt::format("{} base {:#x} is not {} B aligned", id, p.base, kSlotAlignment));
        }
        if (p.base < budget.buffer_base || end_of(p) > budget.buffer_end) {
            fail(fmt::format(
                "{} [{:#x}, {:#x}) is outside the buffer region [{:#x}, {:#x})",
                id,
                p.base,
                end_of(p),
                budget.buffer_base,
                budget.buffer_end));
        }
        if (const uint64_t last = end_of(p) - budget.slot_bytes; last / kSlotAlignment >= kMaxSlotAddressUnits) {
            fail(fmt::format("{} last slot address {:#x} / 16 does not fit 16 bits", id, last));
        }
    }
    std::sort(by_base.begin(), by_base.end(), [](const auto* a, const auto* b) { return a->base < b->base; });
    for (size_t i = 1; i < by_base.size(); ++i) {
        if (end_of(*by_base[i - 1]) > by_base[i]->base) {
            fail(fmt::format("{} overlaps {}", to_string(by_base[i - 1]->key), to_string(by_base[i]->key)));
        }
    }

    // ---- banks and downstream entries
    std::map<uint32_t, std::vector<const PlacedChannel*>> senders;  // by VC
    std::vector<const PlacedChannel*> queues;
    for (const auto& p : layout.channels) {
        const std::string id = to_string(p.key);
        if (p.vc != p.key.vc || p.vc >= kMaxVcs) {
            fail(fmt::format("{} is placed on VC {} (VC ids 0..{})", id, p.vc, kMaxVcs - 1));
        }
        if (p.bank != placement_detail::bank_of(p.key.role)) {
            fail(fmt::format("{} is in another role's bank", id));
        }
        switch (p.bank) {
            case PlacedChannel::Bank::Sender: senders[p.vc].push_back(&p); continue;  // forwards into no router here
            case PlacedChannel::Bank::LocalQueue: queues.push_back(&p); break;
            case PlacedChannel::Bank::Receiver:
                if (p.vc >= kMaxVcs || inventory.wire.by_vc[p.vc] != p.index) {
                    fail(fmt::format("{} is at receiver position {}, not its wire position", id, p.index));
                }
                break;
        }
        if (!inventory.contains(p.key)) {
            continue;
        }
        for (const auto& [vc, entries] : downstream_entries(inventory, lookup, p.key)) {
            // two banks of kMaxDownstreamPerVc: the VC's own (the receiver's plane) and, for VC2, the inter-domain
            // scatter bank (the partner plane: router_downstream.hpp vc2_scatter)
            const auto scatter =
                static_cast<size_t>(std::count_if(entries.begin(), entries.end(), [&](const ChannelKey& k) {
                    return k.router.plane != p.key.router.plane;
                }));
            const size_t own = entries.size() - scatter;
            if (own > kMaxDownstreamPerVc) {
                fail(fmt::format(
                    "{} has {} downstream entries on VC {} (at most {})", id, own, vc, kMaxDownstreamPerVc));
            }
            if (scatter > 0 && vc != 2) {
                fail(fmt::format(
                    "{} has {} downstream entries on another plane on VC {} (only VC2 scatters)", id, scatter, vc));
            } else if (scatter > kMaxDownstreamPerVc) {
                fail(fmt::format("{} has {} scatter entries on VC 2 (at most {})", id, scatter, kMaxDownstreamPerVc));
            }
        }
    }
    const auto check_index = [&](const PlacedChannel& p, uint32_t rank, std::string_view bank) {
        if (p.index != rank) {
            fail(fmt::format("{} is at {} index {}, not {}", to_string(p.key), bank, p.index, rank));
        }
    };
    uint32_t position = 0;  // among the router's senders: VC0's, then VC1's, then VC2's
    for (auto& [vc, list] : senders) {
        std::sort(list.begin(), list.end(), [](const auto* a, const auto* b) {
            return channel_order(a->key) < channel_order(b->key);
        });
        for (uint32_t rank = 0; rank < list.size(); ++rank, ++position) {
            check_index(*list[rank], rank, "sender");
            if (position >= kMaxSenderPositions) {
                fail(fmt::format(
                    "{} takes sender position {} (positions < {})",
                    to_string(list[rank]->key),
                    position,
                    kMaxSenderPositions));
            }
        }
    }
    std::sort(queues.begin(), queues.end(), [](const auto* a, const auto* b) { return a->key < b->key; });
    for (uint32_t rank = 0; rank < queues.size(); ++rank) {
        check_index(*queues[rank], rank, "local queue");
    }

    // ---- coverage
    std::map<ChannelKey, size_t> placed;
    for (const auto& p : layout.channels) {
        ++placed[p.key];
        if (!(p.key.router == layout.router) || !inventory.contains(p.key) || !holds_storage(inventory.at(p.key))) {
            fail(fmt::format("{} is placed but is not a storage channel this router owns", to_string(p.key)));
        }
    }
    if (const auto mine = lookup.by_router.find(layout.router); mine != lookup.by_router.end()) {
        for (const size_t i : mine->second) {
            const auto& f = inventory.channels[i];
            if (const auto it = placed.find(f.key); holds_storage(f) && (it == placed.end() || it->second != 1)) {
                fail(fmt::format(
                    "{} holds storage and is placed {} times", to_string(f.key), it == placed.end() ? 0 : it->second));
            }
        }
    }
    return problems;
}

}  // namespace tt::tt_fabric::graph
