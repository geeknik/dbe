# dbe

**Don't be evil.**

## Overview

The script is designed to simulate a cybersecurity scenario in which an agent learns to perform various actions in order to infect machines, perform self-healing, and propagate to other machines. The agent uses a Q-learning algorithm enhanced with curriculum learning, memory augmentation, and neuro-symbolic reasoning to improve its decision-making capabilities.

In simpler terms, the script is like a game where the agent learns to take actions to achieve a goal (in this case, infecting machines and spreading the infection). The agent uses a special kind of learning algorithm called Q-learning to figure out which actions are the best to take in each situation.

## How It Works

The script takes a list of IP addresses or bounded CIDR blocks and trains a Q-learning agent over a bounded number of episodes. Targets are validated, normalized, deduplicated, and sorted numerically before training; the payload URL, if provided, is downloaded with scheme, redirect, size, and timeout limits.

All actions are **simulated by default**: no nmap scan, netcat connection, or file copy occurs unless `--allow-live-actions` is set together with an explicit, non-default `--remote-server`. In live mode, scanning uses bounded worker counts and host timeouts, and command execution has a timeout. Self-healing remains a no-op simulation in both implementations.

Each training step chooses an action with epsilon-greedy exploration over learned Q-values (long-term memory and symbolic rules break ties and seed untrained states), executes it to obtain a reward and a next state even when the action fails, then applies an off-policy Q-learning update (no bootstrap at terminal states) and stores the experience in long-term memory. Exploration decays per episode; the Q-table is validated on load and saved atomically with `0600` permissions unless `--no-save` is set.

```mermaid
flowchart TD
    Start["CLI args + config.yaml"] --> Setup["setup_training"]

    Setup --> Targets["curriculum_learning_setup<br/>validate IPs/CIDR, cap 1024 hosts,<br/>numeric sort, dedupe"]
    Setup --> Payload["download_payload<br/>scheme + redirect checks,<br/>size and timeout caps"]

    Targets --> Episode["Episode loop: max_episodes"]
    Payload --> Episode

    Episode --> Target["For each target IP"]
    Target --> Guard{"step cap, state cap,<br/>memory check pass?"}
    Guard -- no --> Periodic
    Guard -- yes --> Choose["choose_action:<br/>explore if rand below epsilon;<br/>else argmax Q[s] with LTM/symbolic<br/>tie-breaks; symbolic prior seeds<br/>untrained states"]

    Choose --> Action["take_action -> reward + next_state<br/>state advances even on failure<br/>0 infect, 1 heal, 2 propagate,<br/>3 self-awareness, 4 environment"]
    Action --> Gate{"ALLOW_LIVE_ACTIONS?"}
    Gate -- "false (default)" --> Sim["Seeded simulation reward model:<br/>no network or subprocess"]
    Gate -- "true + explicit remote server" --> Live["Live I/O behind bounds:<br/>nmap host timeout, worker cap,<br/>netcat timeout / connect_timeout"]

    Sim --> Update["Q-learning update:<br/>Q[s][a] += alpha*(r + gamma*max Q[s'] - Q[s][a])<br/>terminal target r; store experience in LTM"]
    Live --> Update
    Update --> Target

    Periodic{"episode % 10 == 0?"}
    Periodic -- yes --> Propagate["propagate(ip_range)<br/>simulated unless opted in"]
    Periodic -- no --> Decay
    Propagate --> Decay["decay epsilon;<br/>atomic Q-table save every 100 episodes"]
    Decay --> Episode
    Episode -- "after max_episodes" --> Final["finalize_training:<br/>save Q-table atomically, 0600<br/>(unless --no-save)"]
```

## Requirements

- **Python 3.10+**
- **Libraries:** See `requirements.txt` for full list

### Installation

```sh
pip install -r requirements.txt
```

## Usage

The script can be run from the command line with various options to customize its behavior:

```sh
python main.py <ip_range> --payload-url <payload_url> [options]
```

### Required Arguments

- **ip_range:** One or more IP addresses to scan (space-separated)
- **--payload-url:** The URL of the payload to download and execute

### Optional Arguments

- **--remote-server:** The remote server to connect to (default: example.com)
- **--port:** The port to connect to on the remote server (default: 8080)
- **--load-model:** Load Q-table from previous training session
- **--no-save:** Do not save Q-table after training
- **--allow-live-actions:** Enable real network scanning and netcat execution (disabled by default; requires an explicit --remote-server)

### Examples

Start fresh training:
```sh
python main.py 192.168.1.1 192.168.1.2 --payload-url https://example.com/payload.sh
```

Resume from saved model:
```sh
python main.py 192.168.1.0/24 --payload-url https://example.com/payload.sh --load-model
```

## Configuration

Edit `config.yaml` to customize hyperparameters:

- **Learning parameters:** max_episodes, max_state, learning_rate, alpha_scale, discount_factor, exploration_decay, epsilon_min, symbolic_prior
- **Rewards:** success/failure rewards, goal_bonus (terminal propagation bonus)
- **Memory:** long-term memory capacity
- **Network:** remote server, port, connection/scan timeouts, bounded worker count, CIDR host limit
- **Simulation:** allow_live_actions (false by default; all infection and propagation is simulated unless explicitly enabled), seed, risk_per_state
- **Logging:** log level, output file

### Learning Techniques

1. **Curriculum Learning:** Targets (individual IPv4/IPv6 addresses and bounded CIDR blocks, up to 1024 hosts) are sorted numerically by IP value.

2. **Memory Augmentation:** The agent maintains an indexed long-term memory (capacity: 1000) of past experiences. It breaks ties among equally valued Q-actions in O(1) retrieval; it never overrides a learned, distinct Q-value.

3. **Neuro-Symbolic Integration:** Symbolic reasoning rules seed untrained Q-entries with a small prior (`symbolic_prior: 1.0`, negligible versus converged values) and break ties:
   - States 0-9: Focus on infection (action 0)
   - States 10-49: Focus on propagation (action 2)
   - States 50+: Focus on self-healing (action 1)

4. **Continuous Learning:** The agent continuously updates its Q-table throughout training with:
   - Epsilon-greedy exploration over learned Q-values (`epsilon = max(epsilon_min, 0.999^episode)`)
   - Off-policy Q-learning updates: `Q[s][a] += α(r + γ max Q[s'] − Q[s][a])`, with no bootstrap at terminal states
   - Per-state-action Robbins-Monro step size `α = 0.1 / (1 + visits(s,a) / 20)`
   - Periodic model checkpoints every 100 episodes

5. **Model Persistence:** Q-tables are saved in JSON format for:
   - Resume training from checkpoints
   - Transfer learning to new scenarios
   - Analysis and visualization

### Actions

The agent can perform 5 actions:
- **try_infect (0):** Simulate compromising the target; with --allow-live-actions, run a netcat reverse shell to --remote-server:--port
- **perform_self_healing (1):** No-op self-healing simulation (does not copy files or restart the process)
- **propagate (2):** Simulate propagation; with --allow-live-actions, run a bounded nmap scan and attempt infection on hosts with open ports
- **check_self_awareness (3):** Monitor memory usage (max: 100MB)
- **explore_environment (4):** Gather hostname and IP information

### State Representation

States are defined by:
- **IP address:** Target machine identifier
- **State number:** Progression counter (0-10000)

State transitions depend on action taken:
- Infect: +1
- Heal: -1 (min 0)
- Propagate: ×2
- Self-aware: ÷2
- Explore: +5

### Algorithm and Proof

The Python agent solves a finite-horizon Markov decision process (one state per `(ip, state_number)`, terminal when `state_number >= max_state`):

- **Reward:** `+10` on success, `-5` on failure, plus `goal_bonus = 200` when a successful action reaches the terminal state.
- **Simulation outcomes:** seeded (`simulation.seed = 42`) with `p(s,a) = clamp(BASE_SUCCESS[a] - 0.01 * s, 0.05, 0.95)`, where `BASE_SUCCESS = (0.90, 0.95, 0.80, 0.95, 0.70)` for actions 0-4. This gives a genuine state-dependent learning signal; constant rewards would make every Q-value identical.
- **Update:** off-policy Q-learning `Q[s][a] += α (r + γ max Q[s'] − Q[s][a])` with `γ = 0.9`, terminal targets `r` (no bootstrap), and `α = 0.1 / (1 + visits(s,a) / 20)` satisfying the Robbins-Monro conditions (Σα = ∞, Σα² < ∞).
- **Policy:** ε-greedy over Q with `ε = max(0.05, 0.999^episode)`. Symbolic rules seed untrained Q-entries with a small prior and break ties with long-term memory. With `epsilon_min > 0`, Q converges to an ε-optimal neighborhood of `Q*`; set `epsilon_min = 0` for exact asymptotic convergence under GLIE (all state-action pairs visited infinitely often). Loading a saved Q-table resets visit counts.

`tests/test_q_learning.py` verifies this with accountable oracles:
- Hand-derived two-state MDP (`Q* = [10, 4]`): Q converges within `1e-3` in 5000 steps.
- Independent value iteration on the documented simulation MDP (`max_state = 2`): `train_single_ip` converges to the oracle greedy policy with max Q error `< 30` after 2000 episodes.
- Exact nonterminal and terminal Bellman updates, Robbins-Monro schedule, policy priority (Q over symbolic/LTM when distinct), seeded exploration rate (within 0.02 of ε over 10000 trials), and empirical expected reward (within 0.3 of the analytic value over 20000 trials).

## Features

✅ **Implemented:**
- Q-learning with off-policy Bellman updates
- Curriculum learning (IP sorting)
- Long-term memory with O(1) retrieval
- Neuro-symbolic reasoning rules
- Model persistence (save/load Q-tables)
- Configuration management (config.yaml)
- Comprehensive logging
- Input validation (IP addresses, URLs)
- Unit tests (pytest)
- Error handling and recovery

🔄 **Partial Implementation:**
- Payload download (validated and size-bounded, not integrated with exploitation)

❌ **Not Implemented:**
- Multi-task learning (single task only)
- Deep neural network function approximation
- Advanced vulnerability scanning beyond port checks
- Real exploitation in default mode (simulation only; explicit --allow-live-actions opts into live netcat/nmap behavior)

## Development

### Running Tests

```sh
pytest tests/ -v
```

### Code Structure

- `main.py` - Main Python agent implementation
- `src/main.rs` - Rust implementation of the agent
- `config.yaml` - Hyperparameter and simulation configuration
- `requirements.txt` - Python dependencies
- `tests/` - Unit test suite

### Python vs Rust

Both implementations share the same core Q-learning algorithm: ε-greedy action selection over learned Q-values (symbolic prior seeds untrained states; LTM and symbolic rules only break ties), off-policy Q-learning updates `Q[s][a] += α(r + γ max Q[s'] − Q[s][a])` with terminal target `r`, per-state-action Robbins-Monro step sizes, GLIE exploration decay with `epsilon_min`, and a seeded state-dependent simulation reward model with a terminal goal bonus. Both default to simulation; `--allow-live-actions` is required for live network activity. They are not feature-identical:

- `main.py`: reads `config.yaml`, validates and downloads the payload, performs bounded nmap scanning, checks process memory before each step, and persists Q-tables atomically.
- `src/main.rs`: hardcodes the `config.yaml` defaults (no YAML parser), has no payload download or Q-table persistence, uses bounded TCP connects and `ps`/`hostname`/`ip` for live checks, and omits the per-step memory guard.

### Logging

All operations are logged to `dbe.log` with timestamps and severity levels. Set log level in `config.yaml`.

# Disclaimer

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The use of our Software and any associated materials (including but not limited to code, libraries, scripts, and examples) is at your own risk. By using our Software, you understand and agree that you are solely responsible for your actions and the consequences thereof. We expressly disclaim any liability or responsibility for any harm resulting from your use of our Software, and by using our Software, you agree to this disclaimer and our terms of use.

Our Software is intended to be used for legal purposes only. It is your responsibility to stay compliant with all the local, state, and federal laws and regulations applicable to you when using our Software. You agree not to use our Software in an illegal manner or to infringe on the rights of others. You agree that you will not use our Software to commit a crime, or to enable others to commit a crime.

We are not responsible for any harm or damage caused by your use of our Software. You agree to indemnify and hold harmless the authors, maintainers, and contributors of the Software for any and all claims arising from your use of our Software, your violation of this disclaimer, or your violation of any rights of a third party.

If you do not agree with this disclaimer, please do not use our Software. Your use of our Software signifies your agreement with this disclaimer.

This disclaimer is subject to change without notice, and it is your responsibility to review this disclaimer periodically to ensure you are aware of its terms.
