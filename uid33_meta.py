import bittensor as bt
sub=bt.Subtensor(network="finney")
print("block", sub.get_current_block())
m=sub.metagraph(netuid=54)
uid=33
ax=m.axons[uid]
print("hotkey", m.hotkeys[uid])
print("ip", ax.ip, "port", ax.port, "serving", ax.is_serving)
print("active", bool(m.active[uid]))
print("last_update", int(m.last_update[uid]))
print("incentive", float(m.incentive[uid]))
print("consensus", float(m.consensus[uid]))
print("vpermit", bool(m.validator_permit[uid]))
