"""Shared plumbing for single-oracle differential harnesses.

A harness supplies a Java oracle (compiled against the pinned client jar and its
libraries), a Rust example probe, and a text input; both programs write one
result line per input line and the outputs must be byte-identical."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import lab, test_rust_parity as base, test_model_baking_parity as baking
from tools.integration_env import run_game


def run_logged(command, build, name, timeout=900, **kwargs):
    path = build / (name + '.log')
    with path.open('w') as log:
        runner = run_game if Path(command[0]).name == 'sunrise-client' else subprocess.run
        result = runner([str(c) for c in command], cwd=lab.ROOT, timeout=timeout,
                        stdout=log, stderr=subprocess.STDOUT, **kwargs)
    if result.returncode:
        # The log stays in the build folder, which CI doesn't keep: a failed cargo build says why here, in the
        # harness's own output. Only cargo's: its text is compiler output, never a program's (vanilla) data.
        if Path(command[0]).name == 'cargo':
            print(cargo_failure(path.read_text(errors='replace')), file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(result.returncode, result.args)


def cargo_failure(log, tail=30):
    """What a failed cargo run's log says: its rendered compiler errors and the last `tail` lines of its own text."""
    errors, text = [], []
    for line in log.splitlines():
        if not line.startswith('{'):
            text.append(line)
            continue
        record = json.loads(line)
        if record.get('reason') == 'compiler-message' and record['message']['level'] == 'error':
            errors.append(record['message']['rendered'].rstrip())
    return '\n'.join(['cargo failed:', *errors, *text[-tail:]])


def javac_test_command(java_major, classpath, classes, *sources):
    """Find dependencies of Java test sources without changing the caller's classpath or runner."""
    return ['javac', '--release', str(java_major), '-proc:none',
            '-sourcepath', lab.ROOT / 'mods/sunrise/src/test/java',
            '-cp', classpath, '-d', classes, *sources]


def compile_oracle(build, oracle_name, jars, libraries, java_major):
    oracle = lab.ROOT / 'mods/sunrise/src/test/java/dev/sunriselab/parity' / (oracle_name + '.java')
    classes = build / 'classes'
    classes.mkdir(parents=True, exist_ok=True)
    dependencies = os.pathsep.join(map(str, [jars['client'], *libraries]))
    run_logged(javac_test_command(java_major, dependencies, classes, oracle),
               build, 'compile-java-' + oracle_name)
    return classes, dependencies, oracle


def build_probe(build, example):
    """Build the sunrise-client probe binary; returns the command that runs probe `example`."""
    run_logged(['cargo', 'build', '--locked', '-p', 'sunrise-client-lib', '--example', 'client_probe'],
               build, 'compile-rust-' + example, env=dict(os.environ, CARGO_BUILD_JOBS='3'))
    import json
    metadata = json.loads(subprocess.check_output(
        ['cargo', 'metadata', '--locked', '--no-deps', '--format-version', '1'], cwd=lab.ROOT))
    return [Path(metadata['target_directory']) / 'debug/examples/client_probe', example]


def java_run(build, classes, dependencies, main_class, args, name, jvm=()):
    run_logged(['java', '-Xmx2g', '-Djava.awt.headless=true', *jvm, '-cp', str(classes) + os.pathsep + dependencies,
                'dev.sunriselab.parity.' + main_class, *args], build, name)


def compare(client_out, rust_out, expected_lines):
    matched = base.compare(client_out, rust_out)
    if matched != expected_lines:
        raise AssertionError(f'Incomplete output: {matched} of {expected_lines} lines')
    return matched


def differential(name, oracle, probe, make_input, scope, sources=(), expected_lines=None):
    """Compile the oracle and probe, run both on one input and require identical output."""
    import platform
    lock, jars, libraries = base.verify_artifacts()
    libraries = baking.client_libraries()
    build = lab.LOCAL / name
    build.mkdir(exist_ok=True)
    report = build / 'report.json'
    report.unlink(missing_ok=True)
    oracle_path = lab.ROOT / 'mods/sunrise/src/test/java/dev/sunriselab/parity' / (oracle + '.java')
    all_sources = [Path(__file__).resolve(), lab.ROOT / 'tools/oracle_harness.py', lab.ROOT / 'tools/test_rust_parity.py',
                   lab.ROOT / 'tools/lab.py', oracle_path, lab.ROOT / 'Cargo.toml', lab.ROOT / 'Cargo.lock',
                   lab.ROOT / 'crates/sunrise-client/Cargo.toml', lab.ROOT / 'crates/sunrise-client/src/lib.rs',
                   lab.ROOT / f'crates/sunrise-client/examples/probe/{probe}.rs', *map(Path, sources)]
    tested = base.source_hashes(all_sources)
    input_path, units = make_input(build)
    input_hash = lab.digest(input_path, 'sha256') if input_path.is_file() else None
    classes, dependencies, _ = compile_oracle(build, oracle, jars, libraries, lock['minecraft']['java_major'])
    command = build_probe(build, probe)
    run_logged([*command, input_path, build / 'rust.txt'], build, 'rust')
    java_run(build, classes, dependencies, oracle, [input_path, build / 'client.txt'], 'client')
    try:
        matched = base.compare(build / 'client.txt', build / 'rust.txt')
    except AssertionError as error:
        raise AssertionError(str(error) + explain(build, str(error))) from None
    if expected_lines is not None and matched != expected_lines:
        raise AssertionError(f'Incomplete output: {matched} of {expected_lines} lines')
    base.ensure_sources_unchanged(all_sources, tested)
    if input_hash is not None and input_hash != lab.digest(input_path, 'sha256'):
        raise AssertionError('Input fixtures changed')
    lab.write_json(report, dict(
        schema=1, minecraft=lock['minecraft']['version'], manifest_sha1=lock['minecraft']['manifest_sha1'],
        platform=platform.platform(), rustc=subprocess.check_output(['rustc', '--version'], text=True).strip(),
        java=subprocess.check_output(['java', '--version'], text=True).splitlines()[0], units=units,
        sources_sha256=tested, input_sha256=input_hash, client_jar_sha256=lab.digest(jars['client'], 'sha256'),
        matched_output_lines=matched, output_sha256=lab.digest(build / 'rust.txt', 'sha256'), scope=scope))
    print(f'{units:,} {name} cases match the pinned client ({matched:,} output lines): {report}', flush=True)
    return matched


def explain(build, message):
    """Summarise differing sections ("== name" blocks) of multi-case outputs."""
    def sections(path):
        out, name = {}, None
        for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
            if line.startswith('== '):
                name = line[3:]
                out[name] = []
            elif name is not None:
                out[name].append(line)
        return out
    left, right = sections(build / 'client.txt'), sections(build / 'rust.txt')
    report, count = '', 0
    for name in left:
        if left[name] != right.get(name):
            count += 1
            if count <= 25:
                case = build / 'cases' / name
                text = case.read_text(encoding='utf-8', errors='replace') if case.is_file() else ''
                a, b = left[name], right.get(name, [])
                diffs = [(x, y) for x, y in zip(a, b) if x != y][:4]
                if len(a) != len(b):
                    diffs.append((f'<{len(a)} lines>', f'<{len(b)} lines>'))
                report += f"\n  case {name}: {text[:300]!r}\n    differences (vanilla, rust): {diffs}"
    return f'\n{count} differing cases.' + report
