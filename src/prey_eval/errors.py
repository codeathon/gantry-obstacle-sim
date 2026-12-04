"""Why its own module: session, calibration and loss handling all stop a run the same way."""


class Abort(Exception):
	"""Stop this run cleanly (ball and gantry stopped, what was recorded is saved)."""
