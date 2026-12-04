import time

from zaber.io_worker import GantryIo


def test_polls_and_sends_latest_command_only():
	pos = {"x": 0.0}
	sent = []

	def read_x():
		time.sleep(0.002)
		pos["x"] += 1.0
		return pos["x"]

	def read_y():
		time.sleep(0.002)
		return 5.0

	io = GantryIo(read_x, read_y, lambda *c: sent.append(c), lambda e: None)
	io.start()
	io.submit((100.0, 0.0, 1.0, 1.0))
	io.submit((200.0, 0.0, 1.0, 1.0))  # replaces the unsent one if it had not gone yet
	time.sleep(0.05)
	io.shutdown()
	assert sent and sent[-1][0] == 200.0
	assert len(sent) <= 2
	x, y, vx, _, t = io.state
	assert x > 1.0 and y == 5.0 and vx > 0.0 and t > 0.0
	assert io.polls >= 3


def test_errors_do_not_kill_the_thread():
	calls = {"n": 0}

	def read_x():
		calls["n"] += 1
		if calls["n"] == 1:
			raise RuntimeError("serial hiccup")
		return 1.0

	errs = []
	io = GantryIo(read_x, lambda: 2.0, lambda *c: None, errs.append)
	io.start()
	time.sleep(0.15)
	io.shutdown()
	assert errs and io.state[0] == 1.0
