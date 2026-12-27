"""A pytest plugin (`-p measure.questions_plugin`): write the questions the decision was asked when the run ends."""

from emmy import emmy_ir


def pytest_sessionfinish(session, exitstatus) -> None:
    emmy_ir._write_questions()
