import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR      = r"C:\Users\maxxa\Downloads\simulationdata"
WAVEFORM_FILE = os.path.join(DATA_DIR, "StripWaveform.phsp")
GAMMA_FILE    = os.path.join(DATA_DIR, "PrimaryGammas.phsp")
OUT_DATASET   = os.path.join(DATA_DIR, "shaper_dataset_9pt.npz")

MAX_EVENTS    = 100000   # Set to 100000 for the full dataset
DT_NS         = 0.01    # Simulation step (0.01 ns = 10 ps)
N_POINTS      = 9       # Exact number of ML input features per waveform
T_WINDOW_NS   = 400.0   # 320 ns / 8 intervals = 40 ns step (25 MSPS ADC)

# Charge Sensitive Amplifier (CSA) & Shaper parameters
C_F_FF        = 50.0    # Feedback capacitance in fF
TAU_F_NS      = 100.0   # CSA feedback decay time constant in ns
USE_SHAPER    = True
TAU_SHAPE_NS  = 45.0    # Peaking time = 60 ns -> pulse width ~ 200 ns

# ==========================================
# 2. LOAD PRIMARY GAMMA ENERGIES
# ==========================================
print("Loading primary gamma energies...", flush=True)
event_energies_mev = {}
with open(GAMMA_FILE, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        parts = line.split()
        if len(parts) >= 11:
            try:
                event_energies_mev[int(parts[10])] = float(parts[5])
            except ValueError:
                continue
print(f"Loaded {len(event_energies_mev)} primary gamma entries.", flush=True)

# ==========================================
# 3. CSA, SHAPER & PROGRESS BAR HELPERS
# ==========================================
def run_csa(current_uA, dt_ns, C_f_fF, tau_f_ns):
    alpha = np.exp(-dt_ns / tau_f_ns)
    v_volts = lfilter([dt_ns / C_f_fF], [1.0, -alpha], current_uA)
    return v_volts * 1000.0  # V -> mV

def run_cr_rc_shaper(v_in, dt_ns, tau_ns, tau_f_ns):
    alpha_s = np.exp(-dt_ns / tau_ns)
    alpha_f = np.exp(-dt_ns / tau_f_ns)
    v_cr = lfilter([1.0, -alpha_f], [1.0, -alpha_s], v_in)
    return lfilter([1.0 - alpha_s], [1.0, -alpha_s], v_cr)

def update_progress(current, total, start_time):
    elapsed = max(time.time() - start_time, 1e-6)
    rate = current / elapsed
    eta = (total - current) / rate if rate > 0 else 0.0
    pct = 100.0 * current / total
    bar_len = 25
    filled = int(bar_len * current // total)
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stdout.write(
        f"\r[{bar}] {pct:5.1f}% | {current}/{total} events | {rate:6.1f} ev/s | ETA: {eta:5.1f}s   "
    )
    sys.stdout.flush()

# ==========================================
# 4. STREAM EVENTS & DOWNSAMPLE TO 9 POINTS
# ==========================================
n_samples = int(round(T_WINDOW_NS / DT_NS))
time_fine = np.arange(n_samples) * DT_NS

sample_idx = np.round(np.linspace(0, n_samples - 1, N_POINTS)).astype(int)
time_9pt   = time_fine[sample_idx].astype(np.float32)

waveforms_9pt    = np.zeros((MAX_EVENTS, N_POINTS), dtype=np.float32)
event_ids        = np.zeros(MAX_EVENTS, dtype=np.int64)
energies_kev     = np.zeros(MAX_EVENTS, dtype=np.float32)
total_charges_fc = np.zeros(MAX_EVENTS, dtype=np.float32)
true_peaks_mv    = np.zeros(MAX_EVENTS, dtype=np.float32)

preview_events = []
count = 0
start_time = time.time()

def process_event(ev_id, t_list, i_list, q_list):
    global count
    if not i_list or count >= MAX_EVENTS:
        return

    i_padded = np.zeros(n_samples, dtype=np.float64)
    raw_i = np.asarray(i_list, dtype=np.float64)
    n_raw = min(len(raw_i), n_samples)
    i_padded[:n_raw] = raw_i[:n_raw]

    v_csa = run_csa(i_padded, DT_NS, C_F_FF, TAU_F_NS)
    v_final = run_cr_rc_shaper(v_csa, DT_NS, TAU_SHAPE_NS, TAU_F_NS) if USE_SHAPER else v_csa

    v_9pt = v_final[sample_idx].astype(np.float32)
    e_kev = event_energies_mev.get(ev_id, np.nan) * 1000.0
    pk_mv = float(np.max(v_final))

    waveforms_9pt[count]    = v_9pt
    event_ids[count]        = ev_id
    energies_kev[count]     = e_kev
    total_charges_fc[count] = q_list[-1]
    true_peaks_mv[count]    = pk_mv

    if count < 5:
        preview_events.append({
            "event_id": ev_id,
            "energy_kev": e_kev,
            "raw_time": np.asarray(t_list),
            "raw_current": raw_i,
            "v_fine": v_final,
            "v_9pt": v_9pt,
        })

    count += 1
    if count % 25 == 0 or count == MAX_EVENTS:
        update_progress(count, MAX_EVENTS, start_time)

print("Streaming waveforms (press Ctrl+C in terminal at any time to stop early and save)...", flush=True)
current_id = None
curr_t, curr_i, curr_q = [], [], []

try:
    with open(WAVEFORM_FILE, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                ev_id = int(parts[0])
                t_val = float(parts[1])
                i_val = float(parts[2])
                q_val = float(parts[3])
            except ValueError:
                continue

            if current_id is None:
                current_id = ev_id
            elif ev_id != current_id:
                process_event(current_id, curr_t, curr_i, curr_q)
                if count >= MAX_EVENTS:
                    break
                current_id = ev_id
                curr_t, curr_i, curr_q = [], [], []

            curr_t.append(t_val)
            curr_i.append(i_val)
            curr_q.append(q_val)

    # Flush final event if end-of-file was reached before MAX_EVENTS
    if count < MAX_EVENTS and current_id is not None:
        process_event(current_id, curr_t, curr_i, curr_q)
        update_progress(count, MAX_EVENTS, start_time)

    print("\nProcessing complete!", flush=True)

except KeyboardInterrupt:
    # Any partially read event in curr_t/curr_i/curr_q is safely discarded
    print(f"\n\nStopped early by user! Saving the {count} completed events...", flush=True)

# ==========================================
# 5. SAVE & PLOT COMPLETED EVENTS
# ==========================================
if count > 0:
    np.savez(
        OUT_DATASET,
        waveforms=waveforms_9pt[:count],
        time_ns=time_9pt,
        event_ids=event_ids[:count],
        energies_kev=energies_kev[:count],
        total_charges_fc=total_charges_fc[:count],
        true_peaks_mv=true_peaks_mv[:count],
    )
    print(f"Saved {count} events of shape {waveforms_9pt[:count].shape} to:\n  {OUT_DATASET}", flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    for res in preview_events:
        axes[0].plot(res["raw_time"], res["raw_current"],
                     label=f"ID {res['event_id']} ({res['energy_kev']:.2f} keV)")
    axes[0].set_title("Input Current Waveform (~2 ns)")
    axes[0].set_xlabel("Time [ns]")
    axes[0].set_ylabel("Current [uA]")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    for res in preview_events:
        line, = axes[1].plot(time_fine, res["v_fine"], linestyle="--", alpha=0.45)
        axes[1].plot(time_9pt, res["v_9pt"], marker="o", linestyle="-", color=line.get_color(),
                     label=f"ID {res['event_id']}")
    axes[1].set_title("Continuous vs. 9-Point Downscaled Pulse")
    axes[1].set_xlabel("Time [ns]")
    axes[1].set_ylabel("Voltage [mV]")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(energies_kev[:count], true_peaks_mv[:count], alpha=0.5, s=10, edgecolors="none")
    axes[2].set_title(f"True Peak Voltage vs. Gamma Energy (N={count})")
    axes[2].set_xlabel("Primary Gamma Energy [keV]")
    axes[2].set_ylabel("Peak Output [mV]")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
else:
    print("No complete events were processed before stopping; nothing was saved.")