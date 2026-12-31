import Foundation

let state = ProcessInfo.processInfo.thermalState

let label: String
let rawValue: Int

switch state {
case .nominal:
    label = "nominal"
    rawValue = 0
case .fair:
    label = "fair"
    rawValue = 1
case .serious:
    label = "serious"
    rawValue = 2
case .critical:
    label = "critical"
    rawValue = 3
@unknown default:
    label = "critical"
    rawValue = state.rawValue
}

print("{\"thermal_state\": \"\(label)\", \"raw_value\": \(rawValue), \"gpu_freq_gating\": \"unavailable_no_sudo\"}")
