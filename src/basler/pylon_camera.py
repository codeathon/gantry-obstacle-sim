"""pypylon InstantCamera grabber. Why: stub AceCamera stays for tests and pointer fallback."""

from __future__ import annotations

import os
import sys
import time

from dataclasses import replace

from basler.fov import fov_from_camera, fov_from_settings
from basler.load import load_camera_config
from basler.optics import ACE_MODEL, GRAB_STRATEGY
from basler.pylon import load_pylon
from basler.pylon_hw import configure_instant_camera
from basler.settings import CameraSettings
from basler.types import CameraFov, CameraFrame
from vision.ground_calib import GroundCam, ground_cam_for_serial, overhead_ground_cam


class PylonAceCamera:
	"""CBaslerUniversalInstantCamera via pypylon. LatestImageOnly."""

	def __init__(
		self,
		settings: CameraSettings | None = None,
		*,
		camera: object | None = None,
		pylon_mod: object | None = None,
		timeout_ms: int = 20,
	) -> None:
		self.settings = settings if settings is not None else load_camera_config()
		self.backend = "pylon"
		self.model = ACE_MODEL
		self.serial = ""
		self.timeout_ms = timeout_ms
		self.GrabStrategy = GRAB_STRATEGY
		self.PixelFormat = "Mono8"
		self.delivered = 0
		self.dropped = 0
		self.last_grab_to_frame_ms = 0.0
		self._injected = camera
		self._pylon = pylon_mod
		self._cam: object | None = None
		self._grabbing = False
		self._index = 0
		self._fov = fov_from_settings(self.settings)

	def open(self) -> None:
		# Why: PylonInitialize + CreateFirstDevice here, not in experiment.
		if self._cam is not None:
			return
		if self._injected is not None:
			self._cam = self._injected
			_call(self._cam, "Open")
			self.model = str(getattr(self._cam, "model", ACE_MODEL))
			self.serial = str(getattr(self._cam, "serial", "") or _serial_of(self._cam))
			return
		self._open_device()

	def configure(self) -> None:
		ground = ground_cam_for_serial(self.serial)
		if ground is not None:
			# Why: camera_config.json is 1920×1200; acA1300-200um is 1280×1024.
			self.settings = replace(self.settings, width=ground.width_px, height=ground.height_px)
		configure_instant_camera(self._require(), self.settings)
		self._fov = _fov_after_configure(self._require(), self.model, ground)
		self.resulting_fps = _resulting_fps(self._require())
		_report_fps(self.settings, self.resulting_fps)
		if self.resulting_fps and self.settings.frame_rate_enable and self.resulting_fps < self.settings.frame_rate_fps - 1.0:
			print("camera link: " + ", ".join(f"{k}={v}" for k, v in _link_info(self._require()).items()), file=sys.stderr)

	def start_grabbing(self) -> None:
		# Why: LatestImageOnly drops stale USB frames, like pylon-track.
		cam = self._require()
		strategy = GRAB_STRATEGY
		if self._pylon is not None:
			strategy = self._pylon.GrabStrategy_LatestImageOnly
		cam.StartGrabbing(strategy)
		self._grabbing = True

	def stop_grabbing(self) -> None:
		if self._cam is not None and self._grabbing:
			_call(self._cam, "StopGrabbing")
		self._grabbing = False

	def retrieve_frame(self) -> CameraFrame | None:
		if not self._grabbing:
			return None
		grab = self._retrieve()
		if grab is None:
			self.dropped += 1
			return None
		try:
			frame = self._frame_from_grab(grab)
			if frame is None:
				self.dropped += 1
			else:
				self.delivered += 1
			return frame
		finally:
			_call(grab, "Release")

	def close(self) -> None:
		self.stop_grabbing()
		if self._cam is not None:
			_call(self._cam, "Close")
			self._cam = None
		if self._injected is None and self._pylon is not None:
			term = getattr(self._pylon, "PylonTerminate", None)
			if callable(term):
				term()

	def fov(self) -> CameraFov:
		return self._fov

	def _require(self) -> object:
		if self._cam is None:
			raise RuntimeError("PylonAceCamera.open first")
		return self._cam

	def _open_device(self) -> None:
		pylon = load_pylon()
		self._pylon = pylon
		init = getattr(pylon, "PylonInitialize", None)
		if callable(init):
			init()
		self._cam = _create_instant_camera(pylon)
		_call(self._cam, "Open")
		self.model = _model_name(self._cam)
		self.serial = _serial_of(self._cam)

	def _retrieve(self):
		cam = self._require()
		handling = None
		if self._pylon is not None:
			handling = getattr(self._pylon, "TimeoutHandling_Return", None)
		if handling is not None:
			return cam.RetrieveResult(self.timeout_ms, handling)
		return cam.RetrieveResult(self.timeout_ms)

	def _frame_from_grab(self, grab: object) -> CameraFrame | None:
		ok = getattr(grab, "GrabSucceeded", False)
		if callable(ok):
			ok = ok()
		if not ok:
			return None
		self._index += 1
		w = int(getattr(grab, "Width", self._fov.width_px))
		h = int(getattr(grab, "Height", self._fov.height_px))
		return CameraFrame(
			frame_index=self._index,
			camera_ts_ns=int(getattr(grab, "TimeStamp", 0) or 0),
			host_time_ns=time.time_ns(),
			width_px=w,
			height_px=h,
			pixels=_pixels_from_grab(grab),
			grab_ok=True,
			camera_block_id=_grab_int(grab, ("BlockID", "GetBlockID", "ImageNumber")),
			camera_skipped=_grab_int(grab, ("GetNumberOfSkippedImages", "NumberOfSkippedImages")),
		)


def _grab_int(grab: object, names: tuple[str, ...]) -> int:
	"""First of these grab-result properties or getters that gives a number; -1 if none does
	(fakes, older pypylon)."""
	for name in names:
		v = getattr(grab, name, None)
		try:
			v = v() if callable(v) else v
			if v is not None:
				return int(v)
		except Exception:  # noqa: BLE001 — property names differ between pypylon versions
			continue
	return -1


def _resulting_fps(cam: object) -> float | None:
	"""The frame rate the camera says it will deliver with these settings. Why: asking for
	200 fps is not getting it — exposure, ROI or the USB link can hold it lower."""
	for name in ("ResultingFrameRate", "BslResultingAcquisitionFrameRate", "ResultingFrameRateAbs"):
		try:
			node = getattr(cam, name)
			return float(node.GetValue() if hasattr(node, "GetValue") else node)
		except Exception:  # noqa: BLE001 — node names differ between ace generations
			continue
	return None


LINK_NODES = ("DeviceLinkSpeed", "DeviceLinkThroughputLimitMode", "DeviceLinkThroughputLimit",
	"DeviceLinkCurrentThroughput", "SensorReadoutTime", "SensorReadoutMode", "ExposureTime", "ExposureOverlapTimeMax",
	"AcquisitionFrameRate", "ResultingFrameRate", "DeviceSFNCVersionMajor")


def _link_info(cam: object) -> dict:
	"""What can hold the frame rate down: USB link speed and throughput limit, sensor
	readout time and mode, exposure. Why printed: 169 fps on the rig (8 Dec 2026) with 200
	asked and a 2 ms exposure is ~222 MB/s, a link limit, not the sensor."""
	out = {}
	for name in LINK_NODES:
		try:
			node = getattr(cam, name)
			out[name] = node.GetValue() if hasattr(node, "GetValue") else node
		except Exception:  # noqa: BLE001 — not every ace has every node
			continue
	return out


def _report_fps(s, got: float | None) -> None:
	if not s.frame_rate_enable:
		return
	if got is None:
		print(f"camera: asked for {s.frame_rate_fps:.0f} fps (camera does not report the resulting rate)")
		return
	print(f"camera: asked for {s.frame_rate_fps:.0f} fps, camera will deliver {got:.1f} fps "
		f"(exposure {s.exposure_time_us:.0f} µs, {s.width}×{s.height})")
	if got < s.frame_rate_fps - 1.0:
		print(f"WARNING: camera limited to {got:.1f} fps — shorten the exposure, reduce the image size, "
			"or check the USB 3 link (DeviceLinkThroughputLimit)", file=sys.stderr)


def _create_instant_camera(pylon: object) -> object:
	tlf = pylon.TlFactory.GetInstance()
	devices = tlf.EnumerateDevices()
	if not devices:
		raise RuntimeError("no Basler camera (EnumerateDevices empty)")
	serial = os.environ.get("PYLON_SERIAL") or os.environ.get("PYLON_CAMERA") or ""
	if not serial:
		# Why: ferret track is the nadir Ace, not the first USB device (often a NIR).
		over = overhead_ground_cam()
		serial = over.serial if over is not None else ""
	info = _pick_device(devices, serial)
	return pylon.InstantCamera(tlf.CreateDevice(info))


def _pick_device(devices: list, serial: str):
	if not serial:
		return devices[0]
	for info in devices:
		get_sn = getattr(info, "GetSerialNumber", None)
		sn = get_sn() if callable(get_sn) else str(info)
		if sn == serial:
			return info
	raise RuntimeError(f"no Basler camera serial {serial}")


def _fov_after_configure(cam: object, model: str, ground: GroundCam | None) -> CameraFov:
	fov = fov_from_camera(cam, model)
	if ground is None:
		return fov
	return CameraFov(
		width_px=fov.width_px or ground.width_px,
		height_px=fov.height_px or ground.height_px,
		offset_x=fov.offset_x,
		offset_y=fov.offset_y,
		gsd_mm_per_px=ground.gsd_mm_per_px,
		model=model,
	)


def _serial_of(cam: object) -> str:
	info = getattr(cam, "GetDeviceInfo", None)
	if callable(info):
		get_sn = getattr(info(), "GetSerialNumber", None)
		if callable(get_sn):
			return str(get_sn())
	return os.environ.get("PYLON_SERIAL") or os.environ.get("PYLON_CAMERA") or ""


def _model_name(cam: object) -> str:
	info = getattr(cam, "GetDeviceInfo", None)
	if callable(info):
		dev = info()
		get_model = getattr(dev, "GetModelName", None)
		if callable(get_model):
			return str(get_model())
	return ACE_MODEL


def _pixels_from_grab(grab: object) -> bytes:
	arr = getattr(grab, "Array", None)
	if arr is not None and hasattr(arr, "tobytes"):
		return bytes(arr.tobytes())
	buf = getattr(grab, "GetBuffer", None)
	if callable(buf):
		return bytes(buf())
	return b""


def _call(obj: object, name: str) -> None:
	fn = getattr(obj, name, None)
	if callable(fn):
		fn()
