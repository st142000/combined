"""
engine.physics
~~~~~~~~~~~~~~
Unified Physics Simulation, Dynamics, and Physical Optics Subsystem.

Provides comprehensive mathematical physics and particle simulations:
  - mechanics: Classical rigid body dynamics, spring oscillators, pendulums, elastic chains
  - particles: Multi-emitter particle systems, explosive bursts, glowing motion trails
  - optics: Geometric ray tracing, refractive lenses, spherical mirrors, optical benches
  - waves: Sinusoidal waves, harmonic superposition, Gaussian wave packets, standing waves
"""

from .mechanics import (
    RigidBody,
    Spring,
    Pendulum,
    SpringChain,
)

from .particles import (
    ParticleSystem,
    PhysicsParticleField,
    Explosion,
    Trail,
)

from ._solver_cache import SolverRollout

from .optics import (
    Ray,
    RayBundle,
    Lens,
    Mirror,
    OpticsScene,
)

from .waves import (
    SineWave,
    WaveSuperposition,
    WavePacket,
    StandingWave,
)

__all__ = [
    # Classical Mechanics
    "RigidBody",
    "Spring",
    "Pendulum",
    "SpringChain",
    # Particle Dynamics & VFX
    "ParticleSystem",
    "PhysicsParticleField",
    "Explosion",
    "Trail",
    "SolverRollout",
    # Geometric Optics & Ray Tracing
    "Ray",
    "RayBundle",
    "Lens",
    "Mirror",
    "OpticsScene",
    # Harmonic & Wave Dynamics
    "SineWave",
    "WaveSuperposition",
    "WavePacket",
    "StandingWave",
]
