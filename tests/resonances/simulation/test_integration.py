#!/usr/bin/env python3
"""
Tests for IntegrationEngine Component
====================================

This module tests the IntegrationEngine class.
"""

import pytest
from unittest.mock import MagicMock, Mock, mock_open, patch

from resonances.data.const import SOLAR_SYSTEM_WITH_SUN
from resonances.simulation import SimulationConfig, IntegrationEngine
from tests.tools import assert_com_at_origin, integrator_of, layout_sim, rebound_test_sim


class TestIntegrationEngine:
    """Test the IntegrationEngine component."""

    def setup_method(self):
        """Set up test fixtures."""
        self.config = SimulationConfig()
        self.engine = IntegrationEngine(self.config)

    def test_solar_system_filename(self):
        """Test solar system filename generation."""
        filename = self.engine._solar_system_filename()
        assert filename.endswith('.bin')
        assert 'solar' in filename.lower()  # More flexible check for 'solar' in filename

    @patch('rebound.Simulation')
    def test_create_solar_system_new(self, mock_simulation):
        """Test creating new solar system."""
        # Mock the simulation
        mock_sim = Mock()
        mock_sim.particles = MagicMock()
        mock_simulation.return_value = mock_sim

        # Mock file not existing; nothing is written (save_to_file is a mock), so nothing is renamed either
        with patch('pathlib.Path.exists', return_value=False), patch('resonances.simulation.integration.os.replace'):
            self.engine.create_solar_system()

        # Verify simulation was created
        mock_simulation.assert_called()
        mock_sim.add.assert_called()
        # REBOUND 5 refuses name= with a Horizons query: the name is set on the particle after it is added
        assert all('name' not in call.kwargs and 'hash' not in call.kwargs for call in mock_sim.add.call_args_list)
        mock_sim.save_to_file.assert_called()
        assert mock_sim.save_to_file.call_args.args[0].endswith('.tmp')  # a new file, renamed into place

    @patch('rebound.Simulation')
    def test_create_solar_system_load(self, mock_simulation):
        """Test loading existing solar system."""
        # Mock the simulation
        mock_sim = layout_sim(SOLAR_SYSTEM_WITH_SUN)  # a cache of the expected layout
        mock_simulation.return_value = mock_sim

        # Mock file existing
        # the file is opened to tell an I/O error from a bad archive: a stand-in for the existing cache
        with patch('pathlib.Path.exists', return_value=True), patch('resonances.simulation.integration.open', mock_open(), create=True):
            self.engine.create_solar_system()

        # Verify simulation was loaded from file
        mock_simulation.assert_called_once()
        assert mock_simulation.call_args.args[0].endswith('.bin')
        assert self.engine.sim is mock_sim

    def test_setup_integrator_saba_alternative(self):
        """Test integrator setup for SABA with different parameters."""
        # Create mock simulation
        rebound_sim = rebound_test_sim()
        self.engine.sim = rebound_sim
        self.config.integrator = 'SABA(8,6,4)'
        self.config.dt = 0.05
        self.config.integration_safe_mode = 1

        self.engine.setup_integrator(N_active=2)

        assert integrator_of(rebound_sim) == ('saba', '8_6_4')
        assert rebound_sim.dt == 0.05
        assert rebound_sim.integrator.safe_mode == 1
        assert_com_at_origin(rebound_sim)

    def test_setup_integrator_saba(self):
        """Test integrator setup for SABA."""
        # Create mock simulation
        rebound_sim = rebound_test_sim()
        self.engine.sim = rebound_sim
        self.config.integrator = 'SABA(10,6,4)'
        self.config.dt = 5.0

        self.engine.setup_integrator(N_active=2)

        assert integrator_of(rebound_sim) == ('saba', '10_6_4')
        assert rebound_sim.dt == 5.0
        assert_com_at_origin(rebound_sim)


if __name__ == '__main__':
    pytest.main([__file__])
