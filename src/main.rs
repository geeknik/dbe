use clap::{App, Arg};
use itertools::Itertools;
use lazy_static::lazy_static;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::Mutex;
use std::time::Duration;

// Defaults mirror config.yaml; config.yaml itself is parsed only by main.py.
const CONNECT_TIMEOUT_SECS: u64 = 5;
const MAX_EPISODES: u32 = 1000;
const MAX_STATE: u32 = 10000;
const REWARD_SUCCESS: f64 = 10.0;
const REWARD_FAILURE: f64 = -5.0;
const GOAL_BONUS: f64 = 200.0;
const INITIAL_LEARNING_RATE: f64 = 0.1;
const ALPHA_SCALE: u64 = 20;
const DISCOUNT_FACTOR: f64 = 0.9;
const INITIAL_EXPLORATION_PROBABILITY: f64 = 1.0;
const EXPLORATION_DECAY: f64 = 0.999;
const EPSILON_MIN: f64 = 0.05;
const SYMBOLIC_PRIOR: f64 = 1.0;
const RISK_PER_STATE: f64 = 0.01;
const SIMULATION_SEED: u64 = 42;
const BASE_SUCCESS: [f64; 5] = [0.90, 0.95, 0.80, 0.95, 0.70];
const MIN_SUCCESS: f64 = 0.05;
const MAX_SUCCESS: f64 = 0.95;
const Q_TIE_TOLERANCE: f64 = 1e-12;
static ALLOW_LIVE_ACTIONS: AtomicBool = AtomicBool::new(false);

/// Seeded, state-dependent simulation of action outcomes, matching Python.
struct SimulationEnvironment {
    rng: StdRng,
}

impl SimulationEnvironment {
    fn new(seed: u64) -> Self {
        SimulationEnvironment {
            rng: StdRng::seed_from_u64(seed),
        }
    }

    fn success_probability(&self, action: i32, state_number: u32) -> f64 {
        if !(0..5).contains(&action) {
            return 0.0;
        }
        (BASE_SUCCESS[action as usize] - RISK_PER_STATE * state_number as f64)
            .clamp(MIN_SUCCESS, MAX_SUCCESS)
    }

    fn execute(&mut self, action: i32, state_number: u32) -> bool {
        self.rng.gen::<f64>() < self.success_probability(action, state_number)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct State {
    ip: String,
    state_number: u32,
}

struct LongTermMemory {
    memory: Mutex<Vec<(State, i32, i32, State)>>,
    capacity: usize,
}

impl LongTermMemory {
    fn new(capacity: usize) -> Self {
        LongTermMemory {
            memory: Mutex::new(Vec::new()),
            capacity,
        }
    }

    fn store(&self, state: State, action: i32, reward: i32, next_state: State) {
        let mut memory = self.memory.lock().unwrap();
        memory.push((state, action, reward, next_state));
        if memory.len() > self.capacity {
            memory.remove(0);
        }
    }

    fn retrieve(&self, state: &State) -> Vec<(State, i32, i32, State)> {
        let memory = self.memory.lock().unwrap();
        memory
            .iter()
            .filter(|(s, _, _, _)| s == state)
            .cloned()
            .collect()
    }

    fn best_action(&self, state: &State) -> Option<i32> {
        let experiences = self.retrieve(state);
        if experiences.is_empty() {
            return None;
        }

        let mut actions: HashMap<i32, Vec<i32>> = HashMap::new();
        for (_, a, r, _) in experiences {
            actions.entry(a).or_default().push(r);
        }

        actions
            .iter()
            .max_by(|a, b| {
                let mean_a: f64 = a.1.iter().map(|&x| x as f64).sum::<f64>() / a.1.len() as f64;
                let mean_b: f64 = b.1.iter().map(|&x| x as f64).sum::<f64>() / b.1.len() as f64;
                mean_a
                    .partial_cmp(&mean_b)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.0.cmp(a.0))
            })
            .map(|(&k, _)| k)
    }
}

lazy_static! {
    static ref LONG_TERM_MEMORY: LongTermMemory = LongTermMemory::new(1000);
}

fn symbolic_reasoning(state: &State) -> Option<i32> {
    if state.state_number < 10 {
        Some(0) // Try infecting when in early states
    } else if state.state_number < 50 {
        Some(2) // Propagate when in intermediate states
    } else if state.state_number >= 50 {
        Some(1) // Perform self-healing when in later states
    } else {
        None
    }
}

fn is_port_open(ip: &str, port: u16) -> bool {
    match ip.parse::<IpAddr>() {
        Ok(addr) => TcpStream::connect_timeout(
            &SocketAddr::new(addr, port),
            Duration::from_secs(CONNECT_TIMEOUT_SECS),
        )
        .is_ok(),
        Err(_) => false,
    }
}

fn try_infect(ip: &str) -> bool {
    if ip.parse::<IpAddr>().is_err() {
        return false;
    }
    if !ALLOW_LIVE_ACTIONS.load(AtomicOrdering::Relaxed) {
        println!("Simulated infection of {}", ip);
        return true;
    }
    is_port_open(ip, 22)
}

fn perform_self_healing(ip: &str) -> bool {
    println!("Self-healing simulation completed for {}", ip);
    true
}

fn propagate(ip_range: &[String]) -> bool {
    propagate_with_env(ip_range, &mut SimulationEnvironment::new(SIMULATION_SEED))
}

fn propagate_with_env(ip_range: &[String], env: &mut SimulationEnvironment) -> bool {
    if !ALLOW_LIVE_ACTIONS.load(AtomicOrdering::Relaxed) {
        let valid = ip_range
            .iter()
            .filter(|ip| ip.parse::<IpAddr>().is_ok())
            .count();
        if valid > 0 {
            println!("Simulated propagation across {} targets", valid);
            return env.execute(2, 0);
        }
        return false;
    }

    let mut vulnerable_machines = vec![];

    for ip in ip_range {
        if is_vulnerable(ip) {
            vulnerable_machines.push(ip.clone());
        }
    }

    let mut infected_any = false;
    for ip in &vulnerable_machines {
        if try_infect(ip) {
            println!("Successfully infected: {}", ip);
            infected_any = true;
        } else {
            println!("Failed to infect: {}", ip);
        }
    }
    infected_any
}

fn is_vulnerable(ip: &str) -> bool {
    // Basic check: an open common port marks the host as vulnerable.
    let common_ports = [21, 22, 23, 80, 443, 3389];

    for port in common_ports.iter() {
        if is_port_open(ip, *port) {
            println!("Port {} is open on {}. Considering vulnerable.", port, ip);
            return true;
        }
    }
    false
}

fn check_self_awareness(_ip: &str) -> bool {
    // This implementation uses `ps` command to get memory usage.
    // It might be platform-dependent (Linux/macOS compatible).
    // For Windows, a different approach would be needed.
    let pid = std::process::id();
    let output = Command::new("ps")
        .arg("-p")
        .arg(pid.to_string())
        .arg("-o")
        .arg("rss=") // Resident Set Size in kilobytes
        .output();

    match output {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if let Some(mem_kb_str) = stdout.trim().split('\n').next() {
                if let Ok(mem_kb) = mem_kb_str.parse::<u64>() {
                    // Define a threshold for memory usage (e.g., 100 MB)
                    let max_memory_mb = 100;
                    let mem_mb = mem_kb / 1024;
                    println!("Current memory usage: {} MB", mem_mb);
                    return mem_mb < max_memory_mb;
                }
            }
            eprintln!("Failed to parse memory usage from ps output.");
            false
        }
        Err(e) => {
            eprintln!(
                "Failed to execute ps command for self-awareness check: {}",
                e
            );
            false
        }
    }
}

fn explore_environment(_ip: &str) -> bool {
    // This implementation uses `hostname` and `ip` commands.
    // It might be platform-dependent (Linux/macOS compatible).
    // For Windows, a different approach would be needed.
    println!("Exploring environment...");

    // Get hostname
    match Command::new("hostname").output() {
        Ok(output) => {
            let hostname = String::from_utf8_lossy(&output.stdout).trim().to_string();
            println!("Hostname: {}", hostname);
        }
        Err(e) => eprintln!("Failed to get hostname: {}", e),
    }

    // Get IP addresses (using `ip addr show` or `ifconfig`)
    let ip_command = if cfg!(target_os = "linux") {
        "ip"
    } else if cfg!(target_os = "macos") {
        "ifconfig"
    } else {
        ""
    };

    if !ip_command.is_empty() {
        let output = if ip_command == "ip" {
            Command::new(ip_command).arg("addr").arg("show").output()
        } else {
            Command::new(ip_command).output()
        };

        match output {
            Ok(output) => {
                let ip_info = String::from_utf8_lossy(&output.stdout).trim().to_string();
                println!("IP Information:\n{}", ip_info);
            }
            Err(e) => eprintln!("Failed to get IP information: {}", e),
        }
    }

    true
}

fn update_state(state: &State, action: i32) -> State {
    match action {
        0 => State {
            ip: state.ip.clone(),
            state_number: state.state_number.saturating_add(1),
        },
        1 => State {
            ip: state.ip.clone(),
            state_number: state.state_number.saturating_sub(1),
        },
        2 => State {
            ip: state.ip.clone(),
            state_number: state.state_number.saturating_mul(2),
        },
        3 => State {
            ip: state.ip.clone(),
            state_number: state.state_number / 2,
        },
        4 => State {
            ip: state.ip.clone(),
            state_number: state.state_number.saturating_add(5),
        },
        _ => state.clone(),
    }
}

fn curriculum_learning_setup(ip_range: Vec<String>) -> Vec<String> {
    ip_range
        .into_iter()
        .filter(|ip| ip.parse::<IpAddr>().is_ok())
        .sorted_by_key(|ip| match ip.parse::<IpAddr>() {
            Ok(IpAddr::V4(addr)) => (4u8, u128::from(u32::from(addr))),
            Ok(IpAddr::V6(addr)) => (6u8, u128::from(addr)),
            Err(_) => (u8::MAX, u128::MAX),
        })
        .collect()
}

fn epsilon_for_episode(episode: u32) -> f64 {
    EPSILON_MIN.max(INITIAL_EXPLORATION_PROBABILITY * EXPLORATION_DECAY.powi(episode as i32))
}

fn step_size(q_visits: &HashMap<(State, i32), u64>, state: &State, action: i32) -> f64 {
    let visits = q_visits.get(&(state.clone(), action)).copied().unwrap_or(0) as f64;
    INITIAL_LEARNING_RATE / (1.0 + visits / ALPHA_SCALE as f64)
}

fn initialize_state_q_values(q_table: &mut HashMap<State, HashMap<i32, f64>>, state: &State) {
    q_table.entry(state.clone()).or_insert_with(|| {
        let mut values: HashMap<i32, f64> = (0..5).map(|a| (a, 0.0)).collect();
        if let Some(symbolic) = symbolic_reasoning(state) {
            values.insert(symbolic, SYMBOLIC_PRIOR);
        }
        values
    });
}

fn q_learning_update(
    q_table: &mut HashMap<State, HashMap<i32, f64>>,
    state: &State,
    action: i32,
    reward: f64,
    next_state: &State,
    alpha: f64,
    terminal: bool,
) {
    initialize_state_q_values(q_table, state);
    let next_value = if terminal {
        0.0
    } else {
        initialize_state_q_values(q_table, next_state);
        q_table[next_state]
            .values()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let target = reward
        + if terminal {
            0.0
        } else {
            DISCOUNT_FACTOR * next_value
        };
    let q_value = q_table.get_mut(state).unwrap().get_mut(&action).unwrap();
    *q_value += alpha * (target - *q_value);
}

fn choose_action(
    q_table: &HashMap<State, HashMap<i32, f64>>,
    state: &State,
    exploration_probability: f64,
    ltm: &LongTermMemory,
    rng: &mut StdRng,
) -> i32 {
    if rng.gen::<f64>() < exploration_probability {
        return rng.gen_range(0..5);
    }

    let candidates: Vec<i32> = match q_table.get(state) {
        Some(actions) if !actions.is_empty() => {
            let best = actions.values().copied().fold(f64::NEG_INFINITY, f64::max);
            (0..5)
                .filter(|&a| {
                    let value = actions.get(&a).copied().unwrap_or(0.0);
                    let tol = (Q_TIE_TOLERANCE * value.abs().max(best.abs())).max(Q_TIE_TOLERANCE);
                    (value - best).abs() <= tol
                })
                .collect()
        }
        _ => (0..5).collect(),
    };

    if let Some(best_ltm_action) = ltm.best_action(state) {
        if candidates.contains(&best_ltm_action) {
            return best_ltm_action;
        }
    }
    if let Some(symbolic_action) = symbolic_reasoning(state) {
        if candidates.contains(&symbolic_action) {
            return symbolic_action;
        }
    }
    candidates[rng.gen_range(0..candidates.len())]
}

fn take_action(
    action: i32,
    current_state: &State,
    env: &mut SimulationEnvironment,
) -> (f64, State) {
    let ip = &current_state.ip;
    let next_state = update_state(current_state, action);
    let success = if ip.parse::<IpAddr>().is_err() {
        false
    } else if !ALLOW_LIVE_ACTIONS.load(AtomicOrdering::Relaxed) {
        env.execute(action, current_state.state_number)
    } else {
        match action {
            0 => try_infect(ip),
            1 => perform_self_healing(ip),
            2 => propagate(std::slice::from_ref(ip)),
            3 => check_self_awareness(ip),
            4 => explore_environment(ip),
            _ => false,
        }
    };
    let mut reward = if success {
        REWARD_SUCCESS
    } else {
        REWARD_FAILURE
    };
    if success && next_state.state_number >= MAX_STATE {
        reward += GOAL_BONUS;
    }
    (reward, next_state)
}

fn train_single_ip(
    q_table: &mut HashMap<State, HashMap<i32, f64>>,
    q_visits: &mut HashMap<(State, i32), u64>,
    ip: &str,
    exploration_probability: f64,
    env: &mut SimulationEnvironment,
    rng: &mut StdRng,
) {
    let mut state = State {
        ip: ip.to_string(),
        state_number: 0,
    };

    while state.state_number < MAX_STATE {
        initialize_state_q_values(q_table, &state);
        let action = choose_action(
            q_table,
            &state,
            exploration_probability,
            &LONG_TERM_MEMORY,
            rng,
        );
        let (reward, next_state) = take_action(action, &state, env);
        initialize_state_q_values(q_table, &next_state);

        let terminal = next_state.state_number >= MAX_STATE;
        let alpha = step_size(q_visits, &state, action);
        q_learning_update(
            q_table,
            &state,
            action,
            reward,
            &next_state,
            alpha,
            terminal,
        );

        *q_visits.entry((state.clone(), action)).or_default() += 1;
        LONG_TERM_MEMORY.store(state.clone(), action, reward as i32, next_state.clone());
        state = next_state;
    }
}

fn train_episode(
    q_table: &mut HashMap<State, HashMap<i32, f64>>,
    q_visits: &mut HashMap<(State, i32), u64>,
    ip_range: &[String],
    episode: u32,
    env: &mut SimulationEnvironment,
    rng: &mut StdRng,
) {
    let exploration_probability = epsilon_for_episode(episode);
    for ip in ip_range {
        train_single_ip(q_table, q_visits, ip, exploration_probability, env, rng);
    }
    if episode % 10 == 0 && !ip_range.is_empty() {
        propagate_with_env(ip_range, env);
    }
}

fn main() {
    let matches = App::new("Self-Improving Agent")
        .arg(
            Arg::with_name("ip_range")
                .required(true)
                .multiple(true)
                .help("List of IP addresses to scan"),
        )
        .arg(
            Arg::with_name("allow_live_actions")
                .long("allow-live-actions")
                .help("Enable live TCP connects (off by default)"),
        )
        .get_matches();

    ALLOW_LIVE_ACTIONS.store(
        matches.is_present("allow_live_actions"),
        AtomicOrdering::Relaxed,
    );

    let ip_range: Vec<String> = matches
        .values_of("ip_range")
        .unwrap()
        .map(String::from)
        .collect();

    let mut q_table: HashMap<State, HashMap<i32, f64>> = HashMap::new();
    let mut q_visits: HashMap<(State, i32), u64> = HashMap::new();
    let mut env = SimulationEnvironment::new(SIMULATION_SEED);
    let mut rng = StdRng::seed_from_u64(SIMULATION_SEED);

    let ip_range = curriculum_learning_setup(ip_range);

    for episode in 0..MAX_EPISODES {
        train_episode(
            &mut q_table,
            &mut q_visits,
            &ip_range,
            episode,
            &mut env,
            &mut rng,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn perform_self_healing_is_simulated() {
        assert!(perform_self_healing("192.168.1.1"));
    }

    #[test]
    fn is_port_open_rejects_invalid_ip() {
        assert!(!is_port_open("not-an-ip", 22));
    }

    #[test]
    fn is_port_open_detects_open_local_listener() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        assert!(is_port_open("127.0.0.1", port));
    }

    #[test]
    fn is_port_open_returns_false_for_closed_local_port() {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        assert!(!is_port_open("127.0.0.1", port));
    }

    #[test]
    fn is_vulnerable_rejects_invalid_ip() {
        assert!(!is_vulnerable("not-an-ip"));
    }

    #[test]
    fn simulated_actions_accept_valid_ips_without_live_opt_in() {
        ALLOW_LIVE_ACTIONS.store(false, AtomicOrdering::Relaxed);
        assert!(try_infect("192.0.2.1"));
        assert!(!try_infect("not-an-ip"));
        assert!(propagate(&["192.0.2.1".to_string()]));
        assert!(!propagate(&["not-an-ip".to_string()]));
    }

    #[test]
    fn update_state_matches_python_transitions() {
        let base = State {
            ip: "192.168.1.1".to_string(),
            state_number: 5,
        };
        assert_eq!(update_state(&base, 0).state_number, 6);
        assert_eq!(update_state(&base, 1).state_number, 4);
        assert_eq!(update_state(&base, 2).state_number, 10);
        assert_eq!(update_state(&base, 3).state_number, 2);
        assert_eq!(update_state(&base, 4).state_number, 10);
        assert_eq!(update_state(&base, 99).state_number, 5);

        let zero = State {
            ip: "192.168.1.1".to_string(),
            state_number: 0,
        };
        assert_eq!(update_state(&zero, 1).state_number, 0);
    }

    #[test]
    fn symbolic_reasoning_matches_python_rules() {
        let state = |n| State {
            ip: "192.168.1.1".to_string(),
            state_number: n,
        };
        assert_eq!(symbolic_reasoning(&state(0)), Some(0));
        assert_eq!(symbolic_reasoning(&state(9)), Some(0));
        assert_eq!(symbolic_reasoning(&state(10)), Some(2));
        assert_eq!(symbolic_reasoning(&state(49)), Some(2));
        assert_eq!(symbolic_reasoning(&state(50)), Some(1));
    }

    #[test]
    fn curriculum_learning_setup_sorts_numerically() {
        let sorted = curriculum_learning_setup(vec![
            "192.168.1.10".to_string(),
            "invalid".to_string(),
            "192.168.1.2".to_string(),
            "2001:db8::1".to_string(),
            "::1".to_string(),
        ]);
        assert_eq!(
            sorted,
            vec!["192.168.1.2", "192.168.1.10", "::1", "2001:db8::1"]
        );
    }

    #[test]
    fn simulation_environment_matches_python_probabilities_and_is_reproducible() {
        let env = SimulationEnvironment::new(SIMULATION_SEED);
        assert!((env.success_probability(0, 0) - 0.90).abs() < 1e-12);
        assert!((env.success_probability(4, 0) - 0.70).abs() < 1e-12);
        assert!((env.success_probability(0, 100) - MIN_SUCCESS).abs() < 1e-12);
        assert_eq!(env.success_probability(99, 0), 0.0);

        let mut a = SimulationEnvironment::new(42);
        let mut b = SimulationEnvironment::new(42);
        for action in 0..5 {
            assert_eq!(a.execute(action, 3), b.execute(action, 3));
        }
    }

    #[test]
    fn epsilon_for_episode_matches_python_schedule() {
        assert!((epsilon_for_episode(0) - 1.0).abs() < 1e-12);
        assert!((epsilon_for_episode(1000) - 0.999_f64.powi(1000)).abs() < 1e-12);
        assert!((epsilon_for_episode(10000) - 0.05).abs() < 1e-12);
        assert_eq!(
            (
                EXPLORATION_DECAY,
                EPSILON_MIN,
                INITIAL_EXPLORATION_PROBABILITY
            ),
            (0.999, 0.05, 1.0)
        );
    }

    #[test]
    fn step_size_matches_python_robbins_monro_schedule() {
        let state = State {
            ip: "192.0.2.1".to_string(),
            state_number: 0,
        };
        let mut visits = HashMap::new();
        assert!((step_size(&visits, &state, 0) - 0.1).abs() < 1e-12);
        visits.insert((state.clone(), 0), 20);
        assert!((step_size(&visits, &state, 0) - 0.05).abs() < 1e-12);
        visits.insert((state.clone(), 0), 40);
        assert!((step_size(&visits, &state, 0) - 0.1 / 3.0).abs() < 1e-12);
        assert_eq!((INITIAL_LEARNING_RATE, ALPHA_SCALE), (0.1, 20));
    }

    #[test]
    fn initialize_state_q_values_seeds_symbolic_prior() {
        let mut q_table = HashMap::new();
        let early = State {
            ip: "192.0.2.1".to_string(),
            state_number: 0,
        };
        let mid = State {
            ip: "192.0.2.1".to_string(),
            state_number: 10,
        };
        initialize_state_q_values(&mut q_table, &early);
        initialize_state_q_values(&mut q_table, &mid);
        assert_eq!(q_table[&early].len(), 5);
        assert_eq!(q_table[&early][&0], SYMBOLIC_PRIOR);
        assert_eq!(q_table[&early][&2], 0.0);
        assert_eq!(q_table[&mid][&2], SYMBOLIC_PRIOR);
    }

    #[test]
    fn q_learning_update_matches_exact_targets() {
        let state = State {
            ip: "192.0.2.1".to_string(),
            state_number: 0,
        };
        let next_state = State {
            ip: "192.0.2.1".to_string(),
            state_number: 1,
        };
        let mut q_table = HashMap::new();
        q_table.insert(state.clone(), (0..5).map(|a| (a, 0.0)).collect());
        q_learning_update(&mut q_table, &state, 0, 10.0, &next_state, 0.5, false);
        assert!((q_table[&state][&0] - 5.45).abs() < 1e-12);
        assert_eq!(q_table[&next_state][&0], SYMBOLIC_PRIOR);

        let terminal_from = State {
            ip: "192.0.2.1".to_string(),
            state_number: MAX_STATE - 1,
        };
        let terminal = State {
            ip: "192.0.2.1".to_string(),
            state_number: MAX_STATE,
        };
        q_learning_update(&mut q_table, &terminal_from, 2, 210.0, &terminal, 0.5, true);
        assert!((q_table[&terminal_from][&2] - 105.0).abs() < 1e-12);
        assert!(!q_table.contains_key(&terminal));
    }

    #[test]
    fn choose_action_prefers_learned_q_over_symbolic_and_ltm() {
        ALLOW_LIVE_ACTIONS.store(false, AtomicOrdering::Relaxed);
        let state = State {
            ip: "192.0.2.1".to_string(),
            state_number: 0,
        };
        let mut q_table = HashMap::new();
        initialize_state_q_values(&mut q_table, &state);
        q_table.get_mut(&state).unwrap().insert(4, 50.0);
        let ltm = LongTermMemory::new(10);
        ltm.store(state.clone(), 1, 100, state.clone());
        assert_eq!(
            choose_action(&q_table, &state, 0.0, &ltm, &mut StdRng::seed_from_u64(42)),
            4
        );
    }

    #[test]
    fn choose_action_breaks_ties_with_ltm_then_symbolic() {
        let state = State {
            ip: "192.0.2.1".to_string(),
            state_number: 0,
        };
        let mut q_table = HashMap::new();
        initialize_state_q_values(&mut q_table, &state);
        for value in q_table.get_mut(&state).unwrap().values_mut() {
            *value = SYMBOLIC_PRIOR;
        }
        let ltm = LongTermMemory::new(10);
        let mut rng = StdRng::seed_from_u64(42);
        assert_eq!(choose_action(&q_table, &state, 0.0, &ltm, &mut rng), 0);

        ltm.store(state.clone(), 3, 50, state.clone());
        assert_eq!(choose_action(&q_table, &state, 0.0, &ltm, &mut rng), 3);
    }

    #[test]
    fn long_term_memory_breaks_equal_means_deterministically() {
        let state = State {
            ip: "192.0.2.1".to_string(),
            state_number: 0,
        };
        let ltm = LongTermMemory::new(10);
        for action in 0..5 {
            ltm.store(state.clone(), action, 10, state.clone());
        }
        assert_eq!(ltm.best_action(&state), Some(0));
    }

    #[test]
    fn choose_action_tie_tolerance_scales_with_q_magnitude() {
        let state = State {
            ip: "192.0.2.1".to_string(),
            state_number: 0,
        };
        let mut q_table = HashMap::new();
        initialize_state_q_values(&mut q_table, &state);
        let actions = q_table.get_mut(&state).unwrap();
        actions.insert(0, 200.0);
        actions.insert(4, 200.0 + 1e-10); // within Python's math.isclose at |Q| ~ 200
        let ltm = LongTermMemory::new(10);
        assert_eq!(
            choose_action(&q_table, &state, 0.0, &ltm, &mut StdRng::seed_from_u64(42)),
            0
        );
    }

    #[test]
    fn take_action_applies_seeded_simulation_and_goal_bonus() {
        ALLOW_LIVE_ACTIONS.store(false, AtomicOrdering::Relaxed);
        let state = State {
            ip: "192.0.2.1".to_string(),
            state_number: MAX_STATE - 1,
        };
        let success_seed = (0..1000)
            .find(|&seed| SimulationEnvironment::new(seed).execute(0, MAX_STATE - 1))
            .unwrap();
        let (reward, next_state) =
            take_action(0, &state, &mut SimulationEnvironment::new(success_seed));
        assert_eq!(reward, REWARD_SUCCESS + GOAL_BONUS);
        assert_eq!(next_state.state_number, MAX_STATE);

        let failure_seed = (0..1000)
            .find(|&seed| !SimulationEnvironment::new(seed).execute(0, MAX_STATE - 1))
            .unwrap();
        let (reward, next_state) =
            take_action(0, &state, &mut SimulationEnvironment::new(failure_seed));
        assert_eq!(reward, REWARD_FAILURE);
        assert_eq!(next_state.state_number, MAX_STATE);

        let invalid = State {
            ip: "not-an-ip".to_string(),
            state_number: 0,
        };
        assert_eq!(
            take_action(
                0,
                &invalid,
                &mut SimulationEnvironment::new(SIMULATION_SEED)
            )
            .0,
            REWARD_FAILURE
        );
    }
}
