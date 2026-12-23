// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Placement of one router's allocated channels in its buffer region, and a check of the result.
//
// place() lays the channels out contiguously from the region's start: senders VC by VC, each VC's in channel_order();
// then receivers by wire position; then local queues (receive relays) in key order. A channel's index is
//   - for a sender, its rank in its VC: so VC0's worker is sender 0, as non-Tensix cores, mux mode and the worker
//     connection table assume;
//   - for a receiver, its wire position (ChannelInventory::wire), which one without storage keeps, taking no bytes;
//   - for a local queue, its rank among the router's queues.
//
// validate() checks a layout against its budget and the inventory without trusting place():
//   - every channel is aligned, inside the region, clear of the others, and at an address the device can hold;
//   - the limits of router_limits.hpp: slots per channel, VCs, sender positions, downstream entries;
//   - every channel is in the bank of its role, at the index above;
//   - the channels placed are exactly the router's own that hold storage, once each.

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "channel_allocator.hpp"
#include "channel_inventory.hpp"
#include "router_limits.hpp"

namespace tt::tt_fabric::graph {

// A router's channel buffer region (the router config's), and the fabric's one slot size.
struct RouterBudget {
    uint32_t buffer_base = 0;
    uint32_t buffer_end = 0;  // exclusive
    uint32_t slot_bytes = 0;

    uint32_t slots() const { return slot_bytes == 0 ? 0 : (buffer_end - buffer_base) / slot_bytes; }
};

struct PlacedChannel {
    enum class Bank : uint8_t { Sender, Receiver, LocalQueue };

    ChannelKey key;
    Bank bank = Bank::Sender;
    uint32_t vc = 0;
    uint32_t index = 0;
    uint32_t base = 0;
    uint32_t slots = 0;
};

struct PlacedRouter {
    RouterKey router;
    std::vector<PlacedChannel> channels;  // in address order
};

// Fails on a region or slot size that isn't aligned (kRegionAlignment, kSlotAlignment).
PlacedRouter place(const RouterAllocation& allocation, const ChannelInventory& inventory, const RouterBudget& budget);

// Built once per inventory, so that validating a router walks only its own channels and their edges.
struct InventoryLookup {
    std::map<RouterKey, std::vector<size_t>> by_router;   // a router's positions in ChannelInventory::channels
    std::unordered_map<ChannelIndex, size_t> by_channel;  // graph channel index -> position in channels
    size_t size = 0;                                      // the inventory's channel count
};
InventoryLookup index_inventory(const ChannelInventory& inventory);

// A receiver's downstream entries, by VC, each VC's in key order: the senders on other routers of its chip that it
// forwards into. A scatter onto a down link's plane counts each plane's sender.
std::map<uint32_t, std::vector<ChannelKey>> downstream_entries(
    const ChannelInventory& inventory, const InventoryLookup& lookup, const ChannelKey& receiver);

// What is wrong with a layout (empty: nothing)
std::vector<std::string> validate(
    const PlacedRouter& layout,
    const RouterBudget& budget,
    const ChannelInventory& inventory,
    const InventoryLookup& lookup);

}  // namespace tt::tt_fabric::graph
