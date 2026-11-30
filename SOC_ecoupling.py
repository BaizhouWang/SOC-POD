#!/usr/bin/env python3
"""SOC-POD electronic couplings from OpenMX Hamiltonian and overlap matrices."""

import os
import numpy as np
import scipy.linalg as sl


# Configuration
RUN_ROOT = "./"
PREFIX   = "c4"
START_I  = 1
END_I    = 1
KP       = np.array([0.0, 0.0, 0.0])
APPLY_LOWDIN =  True
IS_SOC        = True

ENFORCE_KRAMERS = True
KRAMERS_E_TOL = 1e-6

NATOMS = 156

ELE_GROUPS = [
    ("C",list(range(1,32+1)), 13),
    ("H",list(range(33,128+1)), 5),
    ("N",list(range(129,136+1)), 13),
    ("Pb",list(range(153,156+1)), 3+6+10+7),
    ("I",list(range(137,152+1)), 3+6+10+7),

]

at = list(range(1,NATOMS+1))
FRAG_DONOR  = [29,21,13,5,133,125,109,117,37, 45,61,53,77,69,101,93,85,28,20,12,4,132,108,124,116,44,36,52,60,68,76,100,84,92,30,102,86,94,22,70,78,54,62,14,6,46,38,134,110,118,126,27,83,99,91,19,75,67,11,51,59,3,43,35,131,115,107,123,155,154,139,148,140,150,142,141,149,147]

FRAG_ACCEPTOR = []
for i in at:
    if i not in FRAG_DONOR:
        FRAG_ACCEPTOR.append(i)

HOMO_D = 108
HOMO_A = 108

N_OCC = 1
N_VIR = 1

OUTPUT_ROOT = "."

WRITE_ENERGIES = True

WRITE_VEFF = True
WRITE_VMAT = True
WRITE_VPAIR = True
WRITE_VPAIR_VEFF = True

WRITE_VWIN = True
WRITE_VWIN_AVG = True


# Output paths
def mode_name():
    return "soc" if IS_SOC else "spinfree"

def energy_dir():
    return os.path.join(OUTPUT_ROOT, "energies", mode_name())

def coupling_dir():
    return os.path.join(OUTPUT_ROOT, "coupling", mode_name())

def ensure_dirs():
    if WRITE_ENERGIES:
        os.makedirs(energy_dir(), exist_ok=True)
    os.makedirs(coupling_dir(), exist_ok=True)

def epath(fname):
    return os.path.join(energy_dir(), fname)

def cpath(fname):
    return os.path.join(coupling_dir(), fname)


# Spinor POD utilities
def lowdin_orthogonalize_complex(H, S):

    S = 0.5 * (S + S.conj().T)
    evals, evecs = sl.eigh(S)
    if np.min(evals) <= 0:
        raise ValueError(f"Overlap matrix has non-positive eigenvalues (min={np.min(evals):.3e}).")
    X = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.conj().T
    Ht = X.conj().T @ H @ X
    return 0.5 * (Ht + Ht.conj().T)

def guess_spinor_ordering_from_S(S2c, tol=1e-8):
    n2 = S2c.shape[0]
    assert n2 % 2 == 0
    n = n2 // 2
    off_block_norm = np.linalg.norm(S2c[:n, n:]) + np.linalg.norm(S2c[n:, :n])
    p = np.array(list(range(0, n2, 2)) + list(range(1, n2, 2)), dtype=int)
    S_perm = S2c[np.ix_(p, p)]
    off_block_norm_perm = np.linalg.norm(S_perm[:n, n:]) + np.linalg.norm(S_perm[n:, :n])
    if off_block_norm < tol and off_block_norm_perm >= tol:
        return "block"
    if off_block_norm_perm < tol and off_block_norm >= tol:
        return "interleaved"
    return "block" if off_block_norm <= off_block_norm_perm else "interleaved"

def spinorize_indices(spatial_idx, ndim_spatial, ordering):
    if ordering == "block":
        return list(spatial_idx) + [i + ndim_spatial for i in spatial_idx]
    if ordering == "interleaved":
        out = []
        for i in spatial_idx:
            out.extend([2 * i, 2 * i + 1])
        return out
    raise ValueError("ordering must be 'block' or 'interleaved'")

def _alpha_positions_in_subspace(full_indices_subspace: list, ndim_spatial: int, ordering: str):

    mask = np.zeros(len(full_indices_subspace), dtype=bool)
    if ordering == "block":

        for k, idx in enumerate(full_indices_subspace):
            mask[k] = (idx < ndim_spatial)
    elif ordering == "interleaved":

        for k, idx in enumerate(full_indices_subspace):
            mask[k] = ((idx % 2) == 0)
    else:
        raise ValueError("ordering must be 'block' or 'interleaved'")
    return mask

def enforce_kramers_pairing_and_gauge(evals: np.ndarray,
                                     C: np.ndarray,
                                     full_idx_subspace: list,
                                     ndim_spatial: int,
                                     ordering: str,
                                     e_tol: float = 1e-6):

    n = len(evals)
    if n % 2 != 0:
        raise ValueError(f"Kramers enforcement expects even number of states, got {n}.")

    alpha_mask = _alpha_positions_in_subspace(full_idx_subspace, ndim_spatial, ordering)
    P = np.diag(alpha_mask.astype(float)).astype(complex)

    Cnew = C.copy()
    evals_new = evals.copy()

    for p in range(0, n, 2):
        de = abs(evals_new[p + 1] - evals_new[p])
        if de > e_tol:

            print(f"WARNING: Kramers pair splitting {de:.3e} exceeds tol {e_tol:.3e} at pair starting index {p}.")

        Cp = Cnew[:, [p, p + 1]]
        Mp = Cp.conj().T @ P @ Cp
        Mp = 0.5 * (Mp + Mp.conj().T)

        w, W = sl.eigh(Mp)
        Cp2 = Cp @ W

        if w[1] > w[0]:

            Cp2 = Cp2[:, [1, 0]]
            evals_new[p], evals_new[p + 1] = evals_new[p + 1], evals_new[p]

        Cnew[:, [p, p + 1]] = Cp2

    return evals_new, Cnew

def kramers_pair_from_spatial_orb(spatial_orb_1based):
    i0 = 2 * (spatial_orb_1based - 1)
    return [i0, i0 + 1]

def veff_soc_from_2x2(V2):
    return float(np.sqrt(0.5 * np.trace(V2 @ V2.conj().T).real))

def flatten_complex_2x2(V):
    out = []
    for x in V.reshape(-1):
        out.extend([float(x.real), float(x.imag)])
    return out

def build_atom_to_ao_offsets(natoms_total, ele_groups):
    atom_ao_count = {i: 0 for i in range(1, natoms_total + 1)}
    for _, atom_list, ao_per_atom in ele_groups:
        for a in atom_list:
            atom_ao_count[a] = ao_per_atom

    missing = [a for a, c in atom_ao_count.items() if c == 0]
    if missing:
        raise ValueError(
            f"Some atoms have 0 AO assigned in ELE_GROUPS. First few missing: {missing[:10]}"
        )

    atom_ao_start = {}
    cur = 0
    for a in range(1, natoms_total + 1):
        atom_ao_start[a] = cur
        cur += atom_ao_count[a]
    return atom_ao_start, atom_ao_count, cur

def act_sp(fragment_atoms_1based, atom_ao_start, atom_ao_count):
    idx = []
    for a in fragment_atoms_1based:
        start = atom_ao_start[a]
        n = atom_ao_count[a]
        idx.extend(list(range(start, start + n)))
    return idx


# Main calculation
def main():
    ensure_dirs()

    from TB2J_OpenMX.ffiparser_patched2 import OpenmxWrapper

    atom_ao_start, atom_ao_count, ndim_book = build_atom_to_ao_offsets(NATOMS, ELE_GROUPS)
    h1_act_sp = act_sp(FRAG_DONOR, atom_ao_start, atom_ao_count)
    h2_act_sp = act_sp(FRAG_ACCEPTOR, atom_ao_start, atom_ao_count)
    if not h1_act_sp or not h2_act_sp:
        raise ValueError("Fragment AO lists are empty. Fill FRAG_DONOR/FRAG_ACCEPTOR and ELE_GROUPS.")

    donor_occ = [HOMO_D - k for k in range(N_OCC)]
    donor_vir = [HOMO_D + 1 + k for k in range(N_VIR)] if N_VIR > 0 else []
    acc_occ   = [HOMO_A - k for k in range(N_OCC)]
    acc_vir   = [HOMO_A + 1 + k for k in range(N_VIR)] if N_VIR > 0 else []

    A_window = acc_occ + acc_vir
    D_window = donor_occ + donor_vir

    Vwin_abs_sum = None
    Vwin_count = 0

    for i in range(START_I, END_I + 1):
        snap_dir = os.path.join(os.getcwd(), RUN_ROOT, str(i))
        openmx = OpenmxWrapper(snap_dir, PREFIX)
        H, S = openmx.HSE_k(KP)

        if IS_SOC:
            n2 = S.shape[0]
            if n2 % 2 != 0:
                raise ValueError(f"Snapshot {i}: SOC mode but matrix size {n2} not even.")
            ndim_eff = n2 // 2
            ordering = guess_spinor_ordering_from_S(S)
        else:
            ndim_eff = S.shape[0]
            ordering = None

        if max(h1_act_sp + h2_act_sp) >= ndim_eff:
            raise ValueError(
                f"Snapshot {i}: fragment AO index exceeds available spatial AOs. "
                f"max(fragment_idx)={max(h1_act_sp+h2_act_sp)} but ndim_eff={ndim_eff}. "
                f"Fix ELE_GROUPS AO bookkeeping to match OpenMX output."
            )

        if IS_SOC:
            if ndim_book != ndim_eff:
                print(f"WARNING snapshot {i}: bookkeeping ndim={ndim_book} but data implies ndim={ndim_eff}. Using ndim_eff.")
            h1_idx = spinorize_indices(h1_act_sp, ndim_eff, ordering)
            h2_idx = spinorize_indices(h2_act_sp, ndim_eff, ordering)
        else:
            h1_idx = h1_act_sp
            h2_idx = h2_act_sp

        if APPLY_LOWDIN:
            H = lowdin_orthogonalize_complex(H, S)

        if WRITE_ENERGIES:
            eva, _ = sl.eigh(H)
            np.savetxt(epath(f"_E_adi_{i}.txt"), eva.real)

        HDD = H[np.ix_(h1_idx, h1_idx)]
        HAA = H[np.ix_(h2_idx, h2_idx)]
        HAD = H[np.ix_(h2_idx, h1_idx)]

        eD, CD = sl.eigh(HDD)
        eA, CA = sl.eigh(HAA)

        if IS_SOC and ENFORCE_KRAMERS:
            eD, CD = enforce_kramers_pairing_and_gauge(eD, CD, h1_idx, ndim_eff, ordering, KRAMERS_E_TOL)
            eA, CA = enforce_kramers_pairing_and_gauge(eA, CA, h2_idx, ndim_eff, ordering, KRAMERS_E_TOL)

        if WRITE_ENERGIES:
            np.savetxt(epath(f"_E_dia1_{i}.txt"), eD.real)
            np.savetxt(epath(f"_E_dia2_{i}.txt"), eA.real)

        VAD_all = CA.conj().T @ HAD @ CD

        if IS_SOC:
            pair_HD = kramers_pair_from_spatial_orb(HOMO_D)
            pair_HA = kramers_pair_from_spatial_orb(HOMO_A)
            Vh_2x2 = VAD_all[np.ix_(pair_HA, pair_HD)]
            Vh_eff = veff_soc_from_2x2(Vh_2x2)

            Ve_2x2 = None
            Ve_eff = None

            if N_VIR > 0:
                pair_LD = kramers_pair_from_spatial_orb(HOMO_D + 1)
                pair_LA = kramers_pair_from_spatial_orb(HOMO_A + 1)
                if max(pair_LD) < VAD_all.shape[1] and max(pair_LA) < VAD_all.shape[0]:
                    Ve_2x2 = VAD_all[np.ix_(pair_LA, pair_LD)]
                    Ve_eff = veff_soc_from_2x2(Ve_2x2)

                else:
                    print(f"INFO snapshot {i}: LUCO-LUCO skipped (not enough Kramers pairs).")

            if WRITE_VEFF:
                with open(cpath(f"_Veff_{i}.txt"), "w") as f:
                    f.write("# Effective couplings \n")
                    f.write("# SOC: Veff = sqrt(0.5*Tr(V V^dagger)) \n")
                    f.write(f"HOCO_HOCO_Veff   {Vh_eff:.16e}     \n ")
                    f.write(f"LUCO_LUCO_Veff  {Ve_eff:.16e}  " if Ve_eff is not None else "LUCO_LUCO_Veff  NA")

            if WRITE_VMAT:
                row = flatten_complex_2x2(Vh_2x2)
                header = "# HOCO-HOCO 2x2 (Re11 Im11 Re12 Im12 Re21 Im21 Re22 Im22) "
                if Ve_2x2 is not None:
                    row += flatten_complex_2x2(Ve_2x2)
                    header += "  LUCO-LUCO 2x2 (Re11 Im11 Re12 Im12 Re21 Im21 Re22 Im22) \n"
                np.savetxt(cpath(f"_Vmat_{i}.txt"), np.array([row]), header=header)

        else:
            idx_HD = HOMO_D - 1
            idx_HA = HOMO_A - 1
            Vh = VAD_all[idx_HA, idx_HD]
            Vh_eff = float(abs(Vh))

            Ve = None
            Ve_eff = None
            if N_VIR > 0:
                idx_LD = HOMO_D
                idx_LA = HOMO_A
                if idx_LD < VAD_all.shape[1] and idx_LA < VAD_all.shape[0]:
                    Ve = VAD_all[idx_LA, idx_LD]
                    Ve_eff = float(abs(Ve))

            if WRITE_VEFF:
                with open(cpath(f"_Veff_{i}.txt"), "w") as f:
                    f.write("# Effective couplings  \n")
                    f.write("# spin-free: Veff = |V|  \n")
                    f.write(f"HOCO_HOCO_Veff  {Vh_eff:.16e}  \n")
                    f.write(f"LUCO_LUCO_Veff  {Ve_eff:.16e}   \n" if Ve_eff is not None else "LUCO_LUCO_Veff  NA")

            if WRITE_VMAT:
                vals = [float(Vh.real), float(Vh.imag)]
                header = "# HOCO-HOCO (Re Im)"
                if Ve is not None:
                    vals += [float(Ve.real), float(Ve.imag)]
                    header += " LUCO-LUCO (Re Im)"
                np.savetxt(cpath(f"_Vmat_{i}.txt"), np.array([vals]), header=header)

        pairwise = {}

        def add_pair_soc(Aorb, Dorb, tag):
            pairA = kramers_pair_from_spatial_orb(Aorb)
            pairD = kramers_pair_from_spatial_orb(Dorb)
            if max(pairA) >= VAD_all.shape[0] or max(pairD) >= VAD_all.shape[1]:
                return
            V2 = VAD_all[np.ix_(pairA, pairD)]
            pairwise[(Aorb, Dorb, tag)] = (V2, veff_soc_from_2x2(V2))

        def add_pair_sf(Aorb, Dorb, tag):
            ia = Aorb - 1
            idd = Dorb - 1
            if ia < 0 or idd < 0:
                return
            if ia >= VAD_all.shape[0] or idd >= VAD_all.shape[1]:
                return
            V = VAD_all[ia, idd]
            pairwise[(Aorb, Dorb, tag)] = (V, float(abs(V)))

        need_pairwise = WRITE_VPAIR or WRITE_VPAIR_VEFF or WRITE_VWIN or WRITE_VWIN_AVG
        if need_pairwise:
            if IS_SOC:
                for Ao in acc_occ:
                    for Do in donor_occ:
                        add_pair_soc(Ao, Do, "occ-occ")
                for Av in acc_vir:
                    for Dv in donor_vir:
                        add_pair_soc(Av, Dv, "vir-vir")
                for Av in acc_vir:
                    for Do in donor_occ:
                        add_pair_soc(Av, Do, "vir-occ")
                for Ao in acc_occ:
                    for Dv in donor_vir:
                        add_pair_soc(Ao, Dv, "occ-vir")
            else:
                for Ao in acc_occ:
                    for Do in donor_occ:
                        add_pair_sf(Ao, Do, "occ-occ")
                for Av in acc_vir:
                    for Dv in donor_vir:
                        add_pair_sf(Av, Dv, "vir-vir")
                for Av in acc_vir:
                    for Do in donor_occ:
                        add_pair_sf(Av, Do, "vir-occ")
                for Ao in acc_occ:
                    for Dv in donor_vir:
                        add_pair_sf(Ao, Dv, "occ-vir")

        if WRITE_VPAIR_VEFF:
            with open(cpath(f"_VpairVeff_{i}.txt"), "w") as f:
                f.write("# A_orb  D_orb  tag  Veff  \n")
                for (Aorb, Dorb, tag), (_, Veff) in sorted(pairwise.items()):
                    f.write(f"{Aorb:5d} {Dorb:5d} {tag:8s} {Veff:.16e}   \n")

        if WRITE_VPAIR:
            with open(cpath(f"_Vpair_{i}.txt"), "w") as f:
                if IS_SOC:
                    f.write("# A_orb  D_orb  tag  Veff  Re11 Im11 Re12 Im12 Re21 Im21 Re22 Im22  \n")
                    for (Aorb, Dorb, tag), (Vobj, Veff) in sorted(pairwise.items()):
                        vals = flatten_complex_2x2(Vobj)
                        f.write(
                            f"{Aorb:5d} {Dorb:5d} {tag:8s} {Veff:.16e} "
                            + " ".join(f"{v:.16e}" for v in vals)
                            + " "      +      "\n"  )
                else:
                    f.write("# A_orb  D_orb  tag  Veff  Re Im  \n")
                    for (Aorb, Dorb, tag), (Vobj, Veff) in sorted(pairwise.items()):
                        f.write(
                            f"{Aorb:5d} {Dorb:5d} {tag:8s} {Veff:.16e} "
                            f"{Vobj.real:.16e} {Vobj.imag:.16e}"   +      "\n"    )

        if WRITE_VWIN:
            Vwin = np.full((len(A_window), len(D_window)), np.nan, dtype=float)
            for r, Aorb in enumerate(A_window):
                for c, Dorb in enumerate(D_window):
                    found = None
                    for tag in ("occ-occ", "vir-vir", "vir-occ", "occ-vir"):
                        key = (Aorb, Dorb, tag)
                        if key in pairwise:
                            found = pairwise[key][1]
                            break
                    if found is not None:
                        Vwin[r, c] = found

            header = "# rows(A): " + " ".join(str(x) for x in A_window) + "\n" +                      "# cols(D): " + " ".join(str(x) for x in D_window)
            np.savetxt(cpath(f"_Vwin_{i}.txt"), Vwin, header=header)

            if WRITE_VWIN_AVG:
                if Vwin_abs_sum is None:
                    Vwin_abs_sum = np.zeros_like(Vwin)
                mask = ~np.isnan(Vwin)
                Vwin_abs_sum[mask] += Vwin[mask]
                Vwin_count += 1

    if WRITE_VWIN_AVG and Vwin_abs_sum is not None and Vwin_count > 0:
        Vwin_avg = Vwin_abs_sum / float(Vwin_count)
        header = "# time-averaged Veff across snapshots\n" +                  "# rows(A): " + " ".join(str(x) for x in A_window) + "\n" +                  "# cols(D): " + " ".join(str(x) for x in D_window)
        np.savetxt(cpath("_Vwin_avg.txt"), Vwin_avg, header=header)
        print(f"Wrote {cpath('_Vwin_avg.txt')} using {Vwin_count} snapshots.")

if __name__ == "__main__":
    main()
