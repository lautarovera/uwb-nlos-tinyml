from nlos.deployment.firmware_report import PASS_STRING, parse_log, parse_size

SIZE_OUTPUT = """\
   text	   data	    bss	    dec	    hex	filename
 120000	   2000	  70000	 192000	  2ee00	gen/bin/nlos_inference_test
"""

LOG_OUTPUT = f"""\
Testing NlosModelMatchesThePcInterpreter
arena_used_bytes=3456
samples=64 max_abs_diff=1 decisions_agree=63
1/1 tests passed
{PASS_STRING}
"""


def test_flash_counts_code_and_initialized_data():
    assert parse_size(SIZE_OUTPUT) == {"flash_bytes": 122_000, "ram_bytes": 72_000}


def test_log_values_and_parity():
    report = parse_log(LOG_OUTPUT)
    assert report["arena_used_bytes"] == 3456 and report["passed"]
    assert report["parity"] == "63/64 decisions, max |diff| 1 int8 step(s)"


def test_a_crashed_run_is_not_passed():
    report = parse_log("Testing NlosModelMatchesThePcInterpreter\nqemu: uncaught target signal")
    assert not report["passed"] and "parity" not in report
