import types

from .py312 import decode

class Tracer:
    """ Top-level tracer object - called from the eval_frame hook. """
    def enter_frame(self, code: types.CodeType):
        print(f"Entering frame: {code.co_name} {code.co_filename}:{code.co_firstlineno}")
        print(f"consts: {code.co_consts}")
        print(f"names: {code.co_names}")
        print(f"nlocals: {code.co_nlocals}")
        print(f"stacksize: {code.co_stacksize}")
        print(f"varnames: {code.co_varnames}")
        instrs = decode.decode(code)
        print(instrs)

    def exit_frame(self):
        print("Exiting frame.")