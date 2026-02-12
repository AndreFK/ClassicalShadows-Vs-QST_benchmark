"""
        CLASSICAL SHADOW MEASUREMENT
The program implements classical shadow measurement by applying a circuit and then measuring
each qubit in a randomly sampled Pauli basis (X, Y, or Z). For each snapshot, random Pauli
measurements are sampled uniformly, and the appropriate basis rotation is applied before
readout in the computational basis.

The classical shadow consists of:
- Measurement outcomes: -1 or 1 for each qubit (converted from 0/1 readout)
- Unitary indices: 0, 1, 2 corresponding to X, Y, Z Pauli measurements

Prerequisites:
    - Having found the resonance frequency of the resonator coupled to the qubit under study (resonator_spectroscopy).
    - Having calibrated qubit pulses (x90, y90, x180, y180) by running qubit spectroscopy, rabi_chevron, power_rabi and updated the state.
    - Having the qubit frequency perfectly calibrated (ramsey).
    - (optional) Having calibrated the readout (readout_frequency, amplitude, duration_optimization IQ_blobs) for better SNR and state discrimination.
    - Set the desired flux bias.
"""

# %% {Imports}
from qualibrate import QualibrationNode, NodeParameters
from quam_libs.components import QuAM, Transmon
from quam_libs.macros import qua_declaration, active_reset, readout_state
from quam_libs.lib.plot_utils import QubitGrid, grid_iter
from quam_libs.lib.save_utils import fetch_results_as_xarray, load_dataset
from qualang_tools.multi_user import qm_session
from qualang_tools.units import unit
from qualang_tools.results import progress_counter, fetching_tool
from qm import SimulationConfig
from qm.qua import *
from typing import Literal, Optional, List, Callable
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import time


# %% {Node_parameters}
class Parameters(NodeParameters):
    qubits: Optional[List[str]] = ["q4"]
    use_state_discrimination: bool = True
    shadow_size: int = 1000  # Number of snapshots in the shadow
    num_averages: int = 1  # Number of averages per snapshot
    flux_point_joint_or_independent: Literal["joint", "independent"] = "independent"
    reset_type_thermal_or_active: Literal["thermal", "active"] = "active"
    simulate: bool = False
    simulation_duration_ns: int = 2500
    timeout: int = 100
    load_data_id: Optional[int] = None
    multiplexed: bool = False
    seed: int = 345324  # Random seed for Pauli sampling

description = """Classical Shadow Measurement:
Implements classical shadow protocol by measuring qubits in random Pauli bases.
Typical Runtime w/Default Params:
20-30s for all qubits
5-8s per qubit
"""

node = QualibrationNode(name="11_Classical_Shadow", description=description, parameters=Parameters())


# %% {Initialize_QuAM_and_QOP}

u = unit(coerce_to_integer=True)

machine = QuAM.load()

config = machine.generate_config()

if node.parameters.load_data_id is None:
    qmm = machine.connect()

if node.parameters.qubits is None or node.parameters.qubits == "":
    qubits = machine.active_qubits
else:
    qubits = [machine.qubits[q] for q in node.parameters.qubits]
num_qubits = len(qubits)


# %% {QUA_program_parameters}
shadow_size = node.parameters.shadow_size
n_avg = node.parameters.num_averages
flux_point = node.parameters.flux_point_joint_or_independent
reset_type = node.parameters.reset_type_thermal_or_active
state_discrimination = node.parameters.use_state_discrimination
seed = node.parameters.seed

# Pre-generate random Pauli measurements (0=X, 1=Y, 2=Z) for all snapshots
# This ensures reproducibility and allows us to pass it to QUA
np.random.seed(seed)
unitary_ids_array = np.random.randint(0, 3, size=(shadow_size, num_qubits))


# %% {Utility functions}
def apply_pauli_basis_rotation(qubit: Transmon, pauli_id: int):
    """
    Apply the basis rotation to measure in the specified Pauli basis.
    
    Args:
        qubit: The qubit to rotate
        pauli_id: 0=X, 1=Y, 2=Z (no rotation needed for Z)
    """
    with switch_(pauli_id, unsafe=True):
        with case_(0):  # X measurement: rotate X to Z using y90
            qubit.xy.play("y90")
        with case_(1):  # Y measurement: rotate Y to Z using -x90
            qubit.xy.play("-x90")
        with case_(2):  # Z measurement: no rotation (already in computational basis)
            pass


def apply_circuit_template(qubit: Transmon):
    """
    Apply the circuit template to the qubit.
    Prepares the |+> state by applying a Hadamard gate (Y90 rotation).
    
    Args:
        qubit: The qubit to apply the circuit to
    """
    # Prepare |+> state: apply Y90 rotation (Hadamard)
    qubit.xy.play("y90")


# %% {QUA_program}
with program() as classical_shadow_individual:
    snapshot = declare(int)
    qubit_idx = declare(int)
    pauli_id = declare(int) 
    I, I_st, Q, Q_st, n, n_st = qua_declaration(num_qubits=num_qubits)
    state = [declare(int) for _ in range(num_qubits)]
    state_st = [declare_stream() for _ in range(num_qubits)]
    unitary_id_st = [declare_stream() for _ in range(num_qubits)]
    snapshot_st = declare_stream()

    unitary_ids_qua = declare(int, value=unitary_ids_array.flatten().tolist())

    for i, qubit in enumerate(qubits):
        align()
        
        machine.set_all_fluxes(flux_point=flux_point, target=qubit)
        
        with for_(snapshot, 0, snapshot < shadow_size, snapshot + 1):
            assign(pauli_id, unitary_ids_qua[snapshot * num_qubits + i])
            save(pauli_id, unitary_id_st[i])
            
            with for_(n, 0, n < n_avg, n + 1):
                if reset_type == "active":
                    active_reset(qubit, "readout")
                else:
                    qubit.resonator.wait(qubit.thermalization_time * u.ns)
                
                qubit.align()

                apply_circuit_template(qubit)
                
                qubit.align()

                apply_pauli_basis_rotation(qubit, pauli_id)
                
                qubit.align()

                readout_state(qubit, state[i])
                
                save(state[i], state_st[i])
            

            save(snapshot, snapshot_st)

    with stream_processing():
        snapshot_st.save("snapshot")
        for i in range(num_qubits):

            state_st[i].buffer(n_avg).map(FUNCTIONS.average()).buffer(shadow_size).save(f"state{i + 1}")

            unitary_id_st[i].buffer(shadow_size).save(f"unitary_id{i + 1}")


with program() as classical_shadow_multiplexed:
    snapshot = declare(int)  
    qubit_idx = declare(int) 
    pauli_id = declare(int)  
    I, I_st, Q, Q_st, n, n_st = qua_declaration(num_qubits=num_qubits)
    state = [declare(int) for _ in range(num_qubits)]
    state_st = [declare_stream() for _ in range(num_qubits)]
    unitary_id_st = [declare_stream() for _ in range(num_qubits)]
    snapshot_st = declare_stream()
    
    # Pre-load the unitary_ids array into QUA
    unitary_ids_qua = declare(int, value=unitary_ids_array.flatten().tolist())

    for i, qubit in enumerate(qubits):
        # Bring the active qubits to the desired frequency point
        machine.set_all_fluxes(flux_point=flux_point, target=qubit)
    
    # Loop over snapshots
    with for_(snapshot, 0, snapshot < shadow_size, snapshot + 1):
        # Save unitary IDs once per snapshot (same for all averages)
        for i, qubit in enumerate(qubits):
            assign(pauli_id, unitary_ids_qua[snapshot * num_qubits + i])
            save(pauli_id, unitary_id_st[i])
        
        # Loop over averages for each snapshot
        with for_(n, 0, n < n_avg, n + 1):
            # Initialize all qubits
            for i, qubit in enumerate(qubits):
                if reset_type == "active":
                    active_reset(qubit, "readout")
                else:
                    qubit.resonator.wait(qubit.thermalization_time * u.ns)
            
            align()
            
            # Apply the circuit template to all qubits
            for i, qubit in enumerate(qubits):
                apply_circuit_template(qubit)
            
            align()
            
            # Apply basis rotations and measure
            for i, qubit in enumerate(qubits):
                # Get the Pauli measurement index for this qubit and snapshot
                assign(pauli_id, unitary_ids_qua[snapshot * num_qubits + i])
                
                # Apply basis rotation to measure in the specified Pauli basis
                apply_pauli_basis_rotation(qubit, pauli_id)
            
            align()
            
            # Measure all qubits
            for i, qubit in enumerate(qubits):
                readout_state(qubit, state[i])
                save(state[i], state_st[i])
        
        save(snapshot, snapshot_st)

    with stream_processing():
        snapshot_st.save("snapshot")
        for i in range(num_qubits):
            state_st[i].buffer(n_avg).map(FUNCTIONS.average()).buffer(shadow_size).save(f"state{i + 1}")
            # Unitary IDs are saved once per snapshot, so just buffer by shadow_size
            unitary_id_st[i].buffer(shadow_size).save(f"unitary_id{i + 1}")


# %% {Simulate_or_execute}
if node.parameters.simulate:
    simulation_config = SimulationConfig(duration=100_000)
    job = qmm.simulate(config, classical_shadow_individual, simulation_config)
    samples = job.get_simulated_samples()
    fig, ax = plt.subplots(nrows=len(samples.keys()), sharex=True)
    for i, con in enumerate(samples.keys()):
        plt.subplot(len(samples.keys()), 1, i + 1)
        samples[con].plot()
        plt.title(con)
    plt.tight_layout()
    node.results["figure"] = plt.gcf()
    node.machine = machine
    node.save()

elif node.parameters.load_data_id is None:
    node.results = {}
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        # Record start time
        start_time = time.time()
        if not node.parameters.multiplexed:
            job = qm.execute(classical_shadow_individual)
        else:
            job = qm.execute(classical_shadow_multiplexed)
        results = fetching_tool(job, ["snapshot"], mode="live")
        while results.is_processing():
            snapshot = results.fetch_all()[0]
            progress_counter(snapshot, shadow_size, start_time=results.start_time)
        # Record end time after job completes
        end_time = time.time()
        execution_time = end_time - start_time
        node.results["execution_time_seconds"] = execution_time
        print(f"Classical shadow job completed in {execution_time:.2f} seconds ({execution_time/60:.2f} minutes)")

    # %% {Data_fetching_and_dataset_creation}
    if node.parameters.load_data_id is None:
        ds = fetch_results_as_xarray(
            job.result_handles,
            qubits,
            {"snapshot": np.arange(shadow_size)},
        )
    else:
        node = node.load_from_id(node.parameters.load_data_id)
        ds = node.results["ds"]
  
    node.results["ds"] = ds

    # %% {Data_analysis}
    # state=0 (ground) -> outcome=-1, state=1 (excited) -> outcome=1
    outcomes = 2 * ds["state"] - 1 
    
   
    unitary_ids = ds["unitary_id"]
    
    shadow_outcomes = outcomes.values
    shadow_unitary_ids = unitary_ids.values  
 
    node.results["shadow_outcomes"] = shadow_outcomes
    node.results["shadow_unitary_ids"] = shadow_unitary_ids
    node.results["outcomes"] = shadow_outcomes
    node.results["unitary_ids"] = shadow_unitary_ids
    
    basis_counts = {}
    for i, qubit in enumerate(qubits):
        ids_for_qubit_i = shadow_unitary_ids[i, :]
        counts = np.bincount(ids_for_qubit_i, minlength=3)
        basis_counts[qubit.name] = {
            'X': int(counts[0]),
            'Y': int(counts[1]),
            'Z': int(counts[2])
        }
    
    print(f"Classical shadow collected:")
    print(f"  Shadow size: {shadow_size}")
    print(f"  Number of qubits: {num_qubits}")
    print(f"  Outcomes shape: {shadow_outcomes.shape}")
    print(f"  Unitary IDs shape: {shadow_unitary_ids.shape}")
    print(f"  Outcome range: [{shadow_outcomes.min()}, {shadow_outcomes.max()}]")
    print(f"  Unitary ID range: [{shadow_unitary_ids.min()}, {shadow_unitary_ids.max()}]")
    print(f"\nBasis counts per qubit:")
    for qubit_name, counts in basis_counts.items():
        print(f"  {qubit_name}: X={counts['X']}, Y={counts['Y']}, Z={counts['Z']}")
    
    node.results["basis_counts"] = basis_counts
    
    shadow_bloch = {}
    shadow_bloch_vectors = {} 
    
    for qi, qubit in enumerate(qubits):
        ids = shadow_unitary_ids[qi, :]   
        outs = shadow_outcomes[qi, :]       
        
        X_mask = (ids == 0)
        Y_mask = (ids == 1)
        Z_mask = (ids == 2)
        
        rX = float(outs[X_mask].mean()) if X_mask.any() else 0.0
        rY = float(outs[Y_mask].mean()) if Y_mask.any() else 0.0
        rZ = float(outs[Z_mask].mean()) if Z_mask.any() else 0.0
        
        shadow_bloch[qubit.name] = {"X": rX, "Y": rY, "Z": rZ}
        shadow_bloch_vectors[qubit.name] = np.array([rX, rY, rZ], dtype=float)
    
    node.results["bloch_vectors_shadow"] = shadow_bloch
    node.results["bloch_vectors"] = shadow_bloch_vectors
    
    print(f"\nBloch vectors from classical shadow:")
    for qubit_name, bloch in shadow_bloch.items():
        print(f"  {qubit_name}: X={bloch['X']:.4f}, Y={bloch['Y']:.4f}, Z={bloch['Z']:.4f}")
    
    # Pauli matrices and identity
    sx = np.array([[0, 1],
                   [1, 0]], dtype=complex)
    
    sy = np.array([[0, -1j],
                   [1j,  0]], dtype=complex)
    
    sz = np.array([[1,  0],
                   [0, -1]], dtype=complex)
    
    Id = np.eye(2, dtype=complex)
    
    density_matrices_shadow = {}
    
    for qubit in qubits:
        bloch = shadow_bloch[qubit.name]  
        rX = float(bloch["X"])
        rY = float(bloch["Y"])
        rZ = float(bloch["Z"])
        
        r_vec = np.array([rX, rY, rZ], dtype=float)

        rho = 0.5 * (Id + rX * sx + rY * sy + rZ * sz)
        
        # Convert complex numbers to JSON-serializable format: [real, imag] for each element
        rho_list = []
        for row in rho:
            rho_list.append([[float(z.real), float(z.imag)] for z in row])
        density_matrices_shadow[qubit.name] = rho_list
    
    node.results["density_matrices_shadow"] = density_matrices_shadow
    
    # Compute fidelities with |+> state: F = (1 + rX)/2
    fidelities_shadow = {}
    for qubit in qubits:
        rX = float(shadow_bloch[qubit.name]["X"])
        # For |+> = (|0> + |1>)/sqrt(2), F = (1 + rX)/2
        fidelities_shadow[qubit.name] = 0.5 * (1.0 + rX)
    
    node.results["fidelities_shadow"] = fidelities_shadow
    
    print(f"\nFidelities with |+> state (from classical shadow):")
    for qubit_name, fidelity in fidelities_shadow.items():
        print(f"  {qubit_name}: F = {fidelity:.4f}")


# %% {Plotting}
if not node.parameters.simulate:

    fig, axes = plt.subplots(1, num_qubits, figsize=(5 * num_qubits, 4))
    if num_qubits == 1:
        axes = [axes]
    
    for i, (ax, qubit) in enumerate(zip(axes, qubits)):
        
        ids_for_qubit_i = shadow_unitary_ids[i, :]
        pauli_counts = np.bincount(ids_for_qubit_i, minlength=3)
        ax.bar(['X', 'Y', 'Z'], pauli_counts, color=['red', 'green', 'blue'], alpha=0.7)
        ax.set_title(f"{qubit.name} - Pauli Measurement Distribution")
        ax.set_xlabel("Pauli Basis")
    
    plt.tight_layout()
    plt.show()
    node.results["pauli_distribution_figure"] = plt.gcf()
    
    fig, axes = plt.subplots(1, num_qubits, figsize=(5 * num_qubits, 4))
    if num_qubits == 1:
        axes = [axes]

    for i, (ax, qubit) in enumerate(zip(axes, qubits)):
        outcomes_i = shadow_outcomes[i, :]       
        basis_i = shadow_unitary_ids[i, :]    

        means = []
        labels = ['X', 'Y', 'Z']
        for b in range(3):
            mask = (basis_i == b)
            if np.any(mask):
                means.append(outcomes_i[mask].mean())
            else:
                means.append(np.nan)  # no shots in this basis

        ax.bar(labels, means, alpha=0.7)
        ax.set_ylim(-1.1, 1.1)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.set_title(f"{qubit.name} - Classical Shadow")
        ax.set_xlabel("Pauli Basis")
        ax.set_ylabel("Average Outcome")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    node.results["outcome_figure"] = plt.gcf()

    # %% {Save_results}
    if not node.parameters.simulate:
        node.outcomes = {q.name: "successful" for q in qubits}
        node.results["initial_parameters"] = node.parameters.model_dump()
        node.machine = machine
        node.save()


# %%

