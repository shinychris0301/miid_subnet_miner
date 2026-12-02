# Run once as Administrator AFTER the reboot (WSL mirrored networking).
# Opens the miner axon port so validators can reach sn54-miner inside WSL.
param([int]$Port = 8091)

New-NetFirewallRule -DisplayName "SN54 miner axon $Port" -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow -Profile Any -ErrorAction SilentlyContinue | Out-Null

# Hyper-V firewall in front of WSL (mirrored mode); WSL VM creator id is fixed.
$wslVm = "{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}"
New-NetFirewallHyperVRule -Name "SN54-axon-$Port" -DisplayName "SN54 miner axon $Port (WSL)" -Direction Inbound -VMCreatorId $wslVm -Protocol TCP -LocalPorts $Port -Action Allow -ErrorAction SilentlyContinue | Out-Null

Get-NetFirewallRule -DisplayName "SN54 miner axon $Port" | Select-Object DisplayName, Enabled, Action
Get-NetFirewallHyperVRule -Name "SN54-axon-$Port" -ErrorAction SilentlyContinue | Select-Object Name, Action
