"""Score the prey toy against a stand-in ferret (a Sphero): run the live chase stack, record
every frame, and turn the recording into states / response / accuracy / fidelity metrics.

Why separate from src/chase: this is test equipment and analysis; the chase stack must not
import it (nor simulation).
"""
