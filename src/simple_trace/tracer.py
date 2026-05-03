import traceback

class Tracer:
    """ Top-level tracer object - called from the eval_frame hook. """
    def enter_frame(self):
        print("Entering frame.")
        traceback.print_stack()

    def exit_frame(self):
        print("Exiting frame.")