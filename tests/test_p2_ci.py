import re
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).parent.parent


def parse_cargo_dependencies(text):
    deps = []
    in_dependencies = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('['):
            in_dependencies = stripped == '[dependencies]'
            continue
        if in_dependencies and '=' in stripped and not stripped.startswith('#'):
            deps.append(stripped.split('=', 1)[0].strip())
    return deps


class TestCiAndLintGates(unittest.TestCase):

    def test_pylintrc_keeps_import_and_dead_code_checks_enabled(self):
        pylintrc = (REPO_ROOT / '.pylintrc').read_text()
        disabled = {
            line.strip().rstrip(',')
            for line in pylintrc.splitlines()
            if line.strip().startswith(('import-', 'unused-', 'wrong-import-', 'subprocess-run-check',
                                        'unspecified-encoding'))
        }
        self.assertEqual(disabled, set())

    def test_ci_workflow_runs_python_lint_tests_and_rust_checks(self):
        workflow = yaml.safe_load((REPO_ROOT / '.github/workflows/pylint.yml').read_text())
        jobs = workflow['jobs']
        self.assertIn('python-lint', jobs)
        self.assertIn('python-tests', jobs)
        self.assertIn('rust', jobs)
        lint_versions = jobs['python-lint']['strategy']['matrix']['python-version']
        self.assertNotIn('3.9', lint_versions, 'Python 3.9 is unavailable on ubuntu-latest')
        self.assertTrue(lint_versions)

        uses = {
            step['uses']
            for job in jobs.values() for step in job['steps'] if 'uses' in step
        }
        self.assertEqual(
            sorted(a for a in uses if a.startswith('actions/checkout@')),
            ['actions/checkout@v5'],
        )
        self.assertEqual(
            sorted(a for a in uses if a.startswith('actions/setup-python@')),
            ['actions/setup-python@v6'],
        )

        lint_run = '\n'.join(step.get('run', '') for step in jobs['python-lint']['steps'])
        self.assertIn('requirements.txt', lint_run)
        self.assertIn('pylint', lint_run)

        test_run = '\n'.join(step.get('run', '') for step in jobs['python-tests']['steps'])
        self.assertIn('pytest', test_run)

        rust_run = '\n'.join(step.get('run', '') for step in jobs['rust']['steps'])
        self.assertIn('cargo fmt --all -- --check', rust_run)
        self.assertIn('cargo clippy --all-targets -- -D warnings', rust_run)
        self.assertIn('cargo test', rust_run)
        self.assertEqual(workflow.get('permissions'), {'contents': 'read'})

    def test_lint_matrix_supports_pylintrc_disable_names(self):
        workflow = yaml.safe_load((REPO_ROOT / '.github/workflows/pylint.yml').read_text())
        lint_job = workflow['jobs']['python-lint']
        versions = lint_job['strategy']['matrix']['python-version']
        lint_install = '\n'.join(step.get('run', '') for step in lint_job['steps'])
        pylintrc = (REPO_ROOT / '.pylintrc').read_text()
        readme = (REPO_ROOT / 'README.md').read_text()
        match = re.search(r'Python (\d+)\.(\d+)\+', readme)
        self.assertIsNotNone(match)
        minimum = tuple(int(part) for part in match.groups())
        for version in versions:
            self.assertGreaterEqual(tuple(int(part) for part in version.split('.')), minimum)

        if 'too-many-positional-arguments' in pylintrc:
            self.assertIn('pylint>=3.3', lint_install)

    def test_cargo_dependencies_are_used_in_source(self):
        deps = parse_cargo_dependencies((REPO_ROOT / 'Cargo.toml').read_text())
        source = (REPO_ROOT / 'src/main.rs').read_text()
        self.assertTrue(deps)
        for dep in deps:
            self.assertIn(f'use {dep}', source, f'Unused Cargo dependency: {dep}')

    def test_readme_flowchart_block_is_well_formed(self):
        readme = (REPO_ROOT / 'README.md').read_text()
        match = re.search(r'```mermaid\n(.*?)\n```', readme, re.DOTALL)
        self.assertIsNotNone(match)
        diagram = match.group(1)
        self.assertTrue(diagram.startswith('flowchart TD'))
        for line in diagram.splitlines():
            self.assertEqual(line.count('"') % 2, 0, f'Unbalanced quotes: {line}')
        self.assertEqual(diagram.count('['), diagram.count(']'))
        self.assertEqual(diagram.count('{'), diagram.count('}'))
        for token in ('ALLOW_LIVE_ACTIONS', 'choose_action', 'Q-learning', 'download_payload'):
            self.assertIn(token, diagram)

    def test_rust_constants_match_config_yaml_defaults(self):
        config = yaml.safe_load((REPO_ROOT / 'config.yaml').read_text())
        source = (REPO_ROOT / 'src/main.rs').read_text()
        expected = {
            'MAX_EPISODES': config['learning']['max_episodes'],
            'MAX_STATE': config['learning']['max_state'],
            'REWARD_SUCCESS': config['rewards']['success'],
            'REWARD_FAILURE': config['rewards']['failure'],
            'GOAL_BONUS': config['rewards']['goal_bonus'],
            'INITIAL_LEARNING_RATE': config['learning']['learning_rate'],
            'ALPHA_SCALE': config['learning']['alpha_scale'],
            'DISCOUNT_FACTOR': config['learning']['discount_factor'],
            'INITIAL_EXPLORATION_PROBABILITY': config['learning']['initial_exploration_probability'],
            'EXPLORATION_DECAY': config['learning']['exploration_decay'],
            'EPSILON_MIN': config['learning']['epsilon_min'],
            'SYMBOLIC_PRIOR': config['learning']['symbolic_prior'],
            'RISK_PER_STATE': config['simulation']['risk_per_state'],
            'SIMULATION_SEED': config['simulation']['seed'],
        }
        for name, value in expected.items():
            match = re.search(rf'^const {name}: [\w<>]+ = (-?[0-9.]+);$', source, re.MULTILINE)
            self.assertIsNotNone(match, f'Missing Rust constant: {name}')
            self.assertAlmostEqual(float(match.group(1)), float(value), places=12, msg=name)


if __name__ == '__main__':
    unittest.main()
