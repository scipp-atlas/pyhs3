"""Test cross-distribution parameter sharing and dependency graph integration."""

from __future__ import annotations

import pyhs3


def test_cross_distribution_parameter_sharing():
    """Test that parameters can be shared between different distribution types in dependency graph."""

    # Create workspace with cross-distribution parameter sharing
    # mean2 parameter is shared between gaussian_dist and histfactory normfactor modifier
    test_workspace_data = {
        "metadata": {"hs3_version": "0.3"},
        "parameter_points": [
            {
                "name": "default_values",
                "parameters": [
                    {"name": "mean2", "value": 1.0},
                    {"name": "sigma2", "value": 0.5},
                    {"name": "x", "value": 1.5},
                    {"name": "mu", "value": 1.0},
                    {"name": "uncorr_bkguncrt_0", "value": 1.0},
                    {"name": "uncorr_bkguncrt_1", "value": 1.0},
                ],
            }
        ],
        "distributions": [
            {
                "mean": "mean2",
                "name": "px",
                "sigma": "sigma2",
                "type": "gaussian_dist",
                "x": "x",
            },
            {
                "name": "model_singlechannel",
                "type": "histfactory_dist",
                "axes": [
                    {"name": "obs_x_singlechannel", "min": 0.0, "max": 2.0, "nbins": 2}
                ],
                "samples": [
                    {
                        "name": "background",
                        "data": {"contents": [50.0, 52.0], "errors": [7.0, 7.2]},
                        "modifiers": [
                            {
                                "name": "Lumi",
                                "parameters": ["mean2"],  # Shared parameter!
                                "type": "normfactor",
                            },
                            {
                                "name": "uncorr_bkguncrt",
                                "type": "shapefactor",
                                "parameters": [
                                    "uncorr_bkguncrt_0",
                                    "uncorr_bkguncrt_1",
                                ],
                            },
                        ],
                    },
                    {
                        "name": "signal",
                        "data": {"contents": [12.0, 11.0], "errors": [3.5, 3.3]},
                        "modifiers": [
                            {"name": "mu", "parameters": ["mu"], "type": "normfactor"}
                        ],
                    },
                ],
            },
        ],
        "functions": [],
        "domains": [{"name": "default_domain", "type": "product_domain", "axes": []}],
        "measurements": [
            {
                "distributions": ["model_singlechannel"],
                "index_cat": "channelCat",
                "indices": [0],
                "labels": ["singlechannel"],
            }
        ],
    }

    # Create workspace and model
    ws_pyhs3 = pyhs3.Workspace(**test_workspace_data)
    model = ws_pyhs3.model(domain="default_domain")

    # Verify model was created successfully (no circular dependencies)
    assert len(model.parameters) == 7
    assert len(model.distributions) == 2

    # Verify cross-distribution parameter sharing
    px_dist = ws_pyhs3.distributions["px"]
    hf_dist = ws_pyhs3.distributions["model_singlechannel"]

    # Both distributions should depend on mean2
    assert "mean2" in px_dist.parameters
    assert "mean2" in hf_dist.parameters

    # Verify the modifier uses the shared parameter
    lumi_modifier = hf_dist.get_internal_nodes()[0]
    assert "mean2" in lumi_modifier.dependencies

    # Verify modifier has unique name in dependency graph: the channel, the
    # positions of the sample and the modifier, and the modifier type
    assert lumi_modifier.name == "model_singlechannel/0/0/normfactor"
    assert model.entity_type("model_singlechannel/0/0/normfactor") == "modifier"
    assert "mean2" in model.parameters

    # Verify other modifiers are also properly named
    assert model.entity_type("model_singlechannel/1/0/normfactor") == "modifier"
    assert "mu" in model.parameters
    assert model.entity_type("model_singlechannel/0/1/shapefactor") == "modifier"
    assert "uncorr_bkguncrt_0" in model.parameters
    assert "uncorr_bkguncrt_1" in model.parameters


def test_histfactory_modifier_unique_naming():
    """Test that modifiers get unique names in dependency graph to avoid parameter conflicts."""

    test_workspace_data = {
        "metadata": {"hs3_version": "0.3"},
        "parameter_points": [
            {
                "name": "default_values",
                "parameters": [
                    {"name": "Lumi", "value": 1.0},
                    {"name": "mu", "value": 1.0},
                ],
            }
        ],
        "distributions": [
            {
                "name": "model_test",
                "type": "histfactory_dist",
                "axes": [{"name": "obs_x", "min": 0.0, "max": 1.0, "nbins": 1}],
                "samples": [
                    {
                        "name": "sample1",
                        "data": {"contents": [50.0], "errors": [7.0]},
                        "modifiers": [
                            {
                                "name": "Lumi",
                                "parameters": ["Lumi"],  # Same name as parameter
                                "type": "normfactor",
                            }
                        ],
                    },
                    {
                        "name": "sample2",
                        "data": {"contents": [30.0], "errors": [5.0]},
                        "modifiers": [
                            {
                                "name": "Lumi",  # Same modifier name (correlated)
                                "parameters": ["Lumi"],
                                "type": "normfactor",
                            },
                            {
                                "name": "mu",
                                "parameters": ["mu"],  # Same name as parameter
                                "type": "normfactor",
                            },
                        ],
                    },
                ],
            }
        ],
        "functions": [],
        "domains": [{"name": "default_domain", "type": "product_domain", "axes": []}],
        "measurements": [
            {
                "distributions": ["model_test"],
                "index_cat": "channelCat",
                "indices": [0],
                "labels": ["test"],
            }
        ],
    }

    # Should build successfully without circular dependencies
    ws_pyhs3 = pyhs3.Workspace(**test_workspace_data)
    model = ws_pyhs3.model(domain="default_domain")

    # Verify no circular dependencies by successful model creation
    assert len(model.parameters) == 3  # should be Lumi, mu, data
    assert len(model.distributions) == 1

    # Verify modifiers have unique names in graph
    assert model.entity_type("model_test/0/0/normfactor") == "modifier"
    assert model.entity_type("model_test/1/0/normfactor") == "modifier"
    assert model.entity_type("model_test/1/1/normfactor") == "modifier"

    # Verify parameters exist separately
    assert "Lumi" in model.parameters
    assert "mu" in model.parameters

    # Verify the modifier objects have the correct dependencies
    hf_dist = ws_pyhs3.distributions["model_test"]
    modifier_names = {
        mod.name: mod.dependencies for mod in hf_dist.get_internal_nodes()
    }

    assert modifier_names["model_test/0/0/normfactor"] == {"Lumi"}
    assert modifier_names["model_test/1/0/normfactor"] == {"Lumi"}
    assert modifier_names["model_test/1/1/normfactor"] == {"mu"}
