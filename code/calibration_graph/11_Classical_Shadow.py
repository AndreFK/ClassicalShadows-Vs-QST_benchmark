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
    qubits: Optional[List[str]] = ["q6"]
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
# Class containing tools to help handling units and conversions.
u = unit(coerce_to_integer=True)
# Instantiate the QuAM class from the state file
machine = QuAM.load()
# Generate the OPX and Octave configurations
config = machine.generate_config()
# Open Communication with the QOP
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
    snapshot = declare(int)  # QUA variable for snapshot index
    qubit_idx = declare(int)  # QUA variable for qubit index
    pauli_id = declare(int)  # QUA variable for Pauli measurement index (0=X, 1=Y, 2=Z)
    I, I_st, Q, Q_st, n, n_st = qua_declaration(num_qubits=num_qubits)
    state = [declare(int) for _ in range(num_qubits)]
    state_st = [declare_stream() for _ in range(num_qubits)]
    unitary_id_st = [declare_stream() for _ in range(num_qubits)]
    snapshot_st = declare_stream()
    
    # Pre-load the unitary_ids array into QUA
    unitary_ids_qua = declare(int, value=unitary_ids_array.flatten().tolist())

    for i, qubit in enumerate(qubits):
        align()
        
        # Bring the active qubits to the desired frequency point
        machine.set_all_fluxes(flux_point=flux_point, target=qubit)
        
        # Loop over snapshots
        with for_(snapshot, 0, snapshot < shadow_size, snapshot + 1):
            # Get the Pauli measurement index for this qubit and snapshot (same for all averages)
            assign(pauli_id, unitary_ids_qua[snapshot * num_qubits + i])
            # Save it once per snapshot (not per average)
            save(pauli_id, unitary_id_st[i])
            
            # Loop over averages for each snapshot
            with for_(n, 0, n < n_avg, n + 1):
                # Initialize the qubit
                if reset_type == "active":
                    active_reset(qubit, "readout")
                else:
                    qubit.resonator.wait(qubit.thermalization_time * u.ns)
                
                qubit.align()
                
                # Apply the circuit template
                apply_circuit_template(qubit)
                
                qubit.align()
                
                # Apply basis rotation to measure in the specified Pauli basis
                apply_pauli_basis_rotation(qubit, pauli_id)
                
                qubit.align()
                
                # Measure in computational basis (Z basis)
                readout_state(qubit, state[i])
                
                # Save measurement outcome
                save(state[i], state_st[i])
            
            # Save snapshot index for progress tracking
            save(snapshot, snapshot_st)

    with stream_processing():
        snapshot_st.save("snapshot")
        for i in range(num_qubits):
            # Buffer by n_avg (average over repetitions), then by shadow_size
            state_st[i].buffer(n_avg).map(FUNCTIONS.average()).buffer(shadow_size).save(f"state{i + 1}")
            # Unitary IDs are saved once per snapshot, so just buffer by shadow_size
            unitary_id_st[i].buffer(shadow_size).save(f"unitary_id{i + 1}")


with program() as classical_shadow_multiplexed:
    snapshot = declare(int)  # QUA variable for snapshot index
    qubit_idx = declare(int)  # QUA variable for qubit index
    pauli_id = declare(int)  # QUA variable for Pauli measurement index (0=X, 1=Y, 2=Z)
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
        
        # Save snapshot index for progress tracking
        save(snapshot, snapshot_st)

    with stream_processing():
        snapshot_st.save("snapshot")
        for i in range(num_qubits):
            # Buffer by n_avg (average over repetitions), then by shadow_size
            state_st[i].buffer(n_avg).map(FUNCTIONS.average()).buffer(shadow_size).save(f"state{i + 1}")
            # Unitary IDs are saved once per snapshot, so just buffer by shadow_size
            unitary_id_st[i].buffer(shadow_size).save(f"unitary_id{i + 1}")


# %% {Simulate_or_execute}
if node.parameters.simulate:
    simulation_config = SimulationConfig(duration=100_000)  # in clock cycles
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
    # Prepare data for saving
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
            # Fetch results
            snapshot = results.fetch_all()[0]
            # Progress bar
            progress_counter(snapshot, shadow_size, start_time=results.start_time)
        # Record end time after job completes
        end_time = time.time()
        execution_time = end_time - start_time
        node.results["execution_time_seconds"] = execution_time
        print(f"Classical shadow job completed in {execution_time:.2f} seconds ({execution_time/60:.2f} minutes)")

    # %% {Data_fetching_and_dataset_creation}
    if node.parameters.load_data_id is None:
        # Fetch the data from the OPX and convert it into a xarray
        ds = fetch_results_as_xarray(
            job.result_handles,
            qubits,
            {"snapshot": np.arange(shadow_size)},
        )
    else:
        node = node.load_from_id(node.parameters.load_data_id)
        ds = node.results["ds"]
    
    # Add the dataset to the node
    node.results = {"ds": ds}

    # %% {Data_analysis}
    # Convert state outcomes from 0/1 to -1/1 (classical shadow convention)
    # state=0 (ground) -> outcome=-1, state=1 (excited) -> outcome=1
    outcomes = 2 * ds["state"] - 1  # Convert 0->-1, 1->1
    
    # Get unitary_ids from the dataset
    # The dataset will have "unitary_id" as the variable name (extracted from "unitary_id1", "unitary_id2", etc.)
    unitary_ids = ds["unitary_id"]
    
    # Create classical shadow format: (outcomes, unitary_ids)
    # outcomes: shape (shadow_size, num_qubits) with values -1 or 1
    # unitary_ids: shape (shadow_size, num_qubits) with values 0, 1, or 2 (X, Y, Z)
    shadow_outcomes = outcomes.values  # shape: (shadow_size, num_qubits)
    shadow_unitary_ids = unitary_ids.values  # shape: (shadow_size, num_qubits)
    
    # Save results
    node.results["shadow_outcomes"] = shadow_outcomes
    node.results["shadow_unitary_ids"] = shadow_unitary_ids
    node.results["outcomes"] = shadow_outcomes
    node.results["unitary_ids"] = shadow_unitary_ids
    
    print(f"Classical shadow collected:")
    print(f"  Shadow size: {shadow_size}")
    print(f"  Number of qubits: {num_qubits}")
    print(f"  Outcomes shape: {shadow_outcomes.shape}")
    print(f"  Unitary IDs shape: {shadow_unitary_ids.shape}")
    print(f"  Outcome range: [{shadow_outcomes.min()}, {shadow_outcomes.max()}]")
    print(f"  Unitary ID range: [{shadow_unitary_ids.min()}, {shadow_unitary_ids.max()}]")


# %% {Plotting}
if not node.parameters.simulate:
    # Plot histogram of Pauli measurements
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
        outcomes_i = shadow_outcomes[i, :]       # ±1 values, shape: (shadow_size,)
        basis_i = shadow_unitary_ids[i, :]       # 0=X,1=Y,2=Z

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
        ax.set_title(f"{qubit.name} - ⟨Outcome⟩ per Pauli Basis")
        ax.set_xlabel("Pauli Basis")
        ax.set_ylabel("Average Outcome (⟨σ⟩)")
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

