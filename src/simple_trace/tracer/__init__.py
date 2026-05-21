import types

from .py312.lower import lower
from simple_trace.ir.pretty_print import format_function

class Tracer:
    """ Top-level tracer object - called from the eval_frame hook. """
    def enter_frame(self, code: types.CodeType):
        print(f"Entering frame: {code.co_name} {code.co_filename}:{code.co_firstlineno}")
        print(f"consts: {code.co_consts}")
        print(f"names: {code.co_names}")
        print(f"nlocals: {code.co_nlocals}")
        print(f"stacksize: {code.co_stacksize}")
        print(f"varnames: {code.co_varnames}")

        lowered = lower(code)
        print(format_function(lowered))

    def exit_frame(self):
        print("Exiting frame.")