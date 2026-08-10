Reporting
=========

This chapter describes the reporting system in CloudAI. In this chapter, we will cover the following topics:

- :ref:`Overview <overview>`
- :ref:`General Flow <general-flow>`
- :ref:`Enabling, Disabling and Configuring Reports <enabling-disabling-and-configuring-reports>`
- :ref:`Reporting Registration <reporting-registration>`
- :ref:`Reporting Configuration Implementation <reporting-configuration-implementation>`

.. _overview:

**Overview**

CloudAI has two reporting levels:

- per-test (per each case in a test scenario)
- per-scenario (per each test scenario)

Reports are generated after the test scenario completes as part of the main CloudAI process. Enabled JUnit reports
also update atomically during execution so interrupted runs retain their latest state. For Slurm, reporting runs on
the login node.

Per-test reports are linked to a particular workload type (e.g. ``NcclTest``). All per-test reports are implemented as part of the ``per_test`` scenario report and can be enabled or disabled via a single configuration option; see :ref:`enabling-disabling-and-configuring-reports`.

To list all available reports, users can use ``cloudai list-reports``. Use verbose output to also print report configurations.


.. _general-flow:

General Flow
------------

- All reports should be registered via ``Registry()`` (``.add_report()`` or ``.add_scenario_report()``)
- Scenario reports are configurable via system config (Slurm-only for now) and scenario config
- Configuration in a scenario config has the highest priority. Next, system config is checked. Then it defaults to report config from the registry
- Finally, the report is generated (or not) according to this final config


.. _enabling-disabling-and-configuring-reports:

Enabling, Disabling and Configuring Reports
-------------------------------------------

.. note::

   Only scenario-level reports can be configured.

Enabling or disabling a report needs to be done in the system configuration:

.. code-block:: toml

   [reports]
   per_test = { enable = false }
   status = { enable = true }

Native JUnit XML
----------------

CloudAI always records structured workload outcomes in ``execution-results.json`` under the scenario result
directory. Native JUnit generation reads this file; it does not parse console logs. JUnit output is disabled by
default during its initial rollout and can be enabled in a scenario or Slurm system configuration:

.. code-block:: toml

   [reports]
   junit = { enable = true, output = "junit.xml", classname = "cloudai.my-system.my-scenario" }

``output`` is relative to the scenario result directory unless it is absolute. ``classname`` is optional; the
default is ``cloudai.<system>.<scenario>``. A run can also enable or override these settings with
``--junit-xml`` and ``--junit-classname``. The same options are accepted by ``generate-report``.

Each iteration or DSE step becomes one testcase. Passed workloads have no result child, semantic failures use
``failure``, skips use ``skipped``, and timeouts, cancellations, setup failures, cleanup failures, or incomplete
executions use ``error``. Whether a workload passed is decided exactly as it is elsewhere in CloudAI, by its
``was_run_successful`` check; the Slurm job state only refines how an already-failed case is labelled. Reports
include bounded, redacted diagnostics and artifact paths, but do not embed stdout or stderr.

XML and the source JSON are written atomically with the same permissions as any other CloudAI artifact, so CI
collectors can read them. During a run the report is refreshed from the in-memory results, so no extra reads of
``execution-results.json`` happen while workloads are executing. A report that would exceed
``max_file_size_bytes`` is degraded rather than dropped:
tracebacks are removed first, then passing cases, and a synthetic ``cloudai.report-truncated`` case records how
many were left out. Report-generation failures are logged and do not change a ``run`` command's exit status; a
direct ``generate-report`` command returns nonzero when the JUnit report itself could not be generated.

.. _reporting-registration:

Reporting Registration
----------------------

Report registration is done via ``Registry`` class:

.. code-block:: python

   Registry().add_scenario_report("per_test", PerTestReporter, ReportConfig(enable=True))

A ``Reporter`` subclass declares its own behaviour through three class attributes rather than being special-cased
by name:

- ``order`` (default ``1``) places it in the generation sequence; lower runs first.
- ``hard_failure`` (default ``False``) makes ``generate-report`` exit nonzero when this report fails to generate.
- ``live_snapshots`` (default ``False``) opts the report into being refreshed during execution, via
  ``generate_snapshot(document)``.

.. _reporting-configuration-implementation:

Reporting Configuration Implementation
---------------------------------------

Each report can define its own configuration, which is constructed and passed as an argument to ``Registry.add_scenario_report``.
The ``reports`` field is parsed during TOML reading and the respective Pydantic model is created for it.

For example, a custom report configuration can be defined as follows:

.. code-block:: python

   class CustomReportConfig(ReportConfig):
       greeting: str

.. code-block:: python

   Registry().add_scenario_report("custom", CustomReport, CustomReportConfig(greeting="default value"))

And it can be used in a test scenario as follows:

.. code-block:: toml

   [reports]
   custom = { enable = true, greeting = "Hello, world!" }
