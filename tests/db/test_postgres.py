import os
import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from uuid import UUID, uuid4

from sqlalchemy import delete, inspect, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.db.models import AgentVersion, Experiment, ForwardHistory, User
from app.db.repositories.experiments import SQLAlchemyExperimentStore
from app.db.repositories.forward import SQLAlchemyForwardStore
from app.db.repositories.users import SQLAlchemyUserStore
from app.db.seed import main as seed
from app.db.session import create_database_engine, get_database_url
from app.modules.auth.service import (
    AuthenticationFailed,
    AuthService,
    UserAlreadyExists,
    password_hash,
)
from app.modules.experiments.entities import (
    ExperimentCheckpoint,
    ExperimentParameters,
    ExperimentResult,
    ExperimentUnavailable,
    MetricSummary,
    SkimProfile,
    VersionCheckpoint,
    VersionResult,
)
from app.modules.inference.entities import ForwardCall, ForwardStats


CONFIG = ExperimentParameters("fact_recall", "max_iterations", 4, max_iterations=2)
PROFILE = SkimProfile("test-model", "https://example.invalid/v1", 10, 30)


def version(
    key, iteration, status, score, *, evaluated=4, evaluation_status="completed"
):
    return VersionCheckpoint(
        key=key,
        parent_key="baseline" if iteration else None,
        iteration=iteration,
        status=status,
        agent_path=f"run/{key}/agent",
        runner_results_path=f"run/{key}/runner/results.jsonl" if evaluated else None,
        evaluation_results_path=f"run/{key}/evaluator/results.jsonl"
        if evaluated == 4
        else None,
        evaluation_summary_path=f"run/{key}/evaluator/summary.json"
        if evaluated
        else None,
        patch_path=f"run/{key}/patch.json" if iteration else None,
        metrics={"fact_recall": MetricSummary(score, evaluated)} if evaluated else {},
        target_metric_value=score,
        improvement=score - 0.5 if iteration and status is not None else None,
        evaluation_status=evaluation_status,
        evaluated_questions=evaluated,
        successful_questions=evaluated,
        failed_questions=0,
    )


def result(checkpoint):
    return VersionResult(
        **{
            field: getattr(checkpoint, field)
            for field in VersionResult.__dataclass_fields__
        }
    )


@unittest.skipUnless(
    os.environ.get("RUN_DB_TESTS") == "1", "Requires disposable PostgreSQL"
)
class PostgreSQLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        url = get_database_url()
        if (
            url is None
            or url.get_backend_name() != "postgresql"
            or url.database != "project180_test"
        ):
            raise RuntimeError(
                "DB tests require the dedicated project180_test database"
            )
        cls.engine = create_database_engine()
        cls.addClassCleanup(cls.engine.dispose)
        cls.sessions = sessionmaker(bind=cls.engine)

    def setUp(self):
        self.users = SQLAlchemyUserStore(self.sessions)
        self.experiments = SQLAlchemyExperimentStore(self.sessions)
        self.forward = SQLAlchemyForwardStore(self.sessions)
        self.owner = self.create_user()
        self.other = self.create_user()

    def create_user(self):
        user = self.users.create_user(f"test-{uuid4().hex}", "unused-test-hash")
        self.addCleanup(self.delete_user, user.id)
        return user.id

    def delete_user(self, owner):
        with self.sessions.begin() as session:
            session.execute(delete(User).where(User.id == UUID(owner)))

    def experiment(self, owner, *, running=True):
        experiment_id = self.experiments.create_pending(
            owner, CONFIG, f"run-{uuid4().hex}"
        )
        if running:
            self.experiments.mark_running(owner, experiment_id)
        return experiment_id

    def checkpoint(
        self, owner, experiment_id, *versions, stage="evaluator", iteration=0, count=0
    ):
        checkpoint = ExperimentCheckpoint(
            run_id=experiment_id,
            current_stage=stage,
            current_iteration=iteration,
            iterations_count=count,
            report_path="run/experiment.json",
            versions=versions,
            skim_profile=PROFILE,
        )
        self.experiments.save_checkpoint(owner, experiment_id, checkpoint)
        return self.experiments.get_experiment(owner, experiment_id)

    def completed(self, owner):
        experiment_id = self.experiment(owner)
        baseline = version("baseline", 0, "baseline", 0.5)
        candidate = version("iteration_001", 1, "accepted", 0.75)
        snapshot = self.checkpoint(
            owner,
            experiment_id,
            baseline,
            candidate,
            stage="decision",
            iteration=1,
            count=1,
        )
        self.experiments.complete(
            owner,
            experiment_id,
            ExperimentResult(
                run_id=experiment_id,
                iterations_count=1,
                stop_reason="max_iterations",
                baseline_metric_value=0.5,
                final_metric_value=0.75,
                improvement=0.25,
                final_version_key=candidate.key,
                final_agent_path="run/final_agent",
                report_path="run/experiment.json",
                versions=(result(baseline), result(candidate)),
                skim_profile=PROFILE,
            ),
        )
        final = self.experiments.get_experiment(owner, experiment_id)
        self.assertEqual(
            [v.version_id for v in snapshot.versions],
            [v.version_id for v in final.versions],
        )
        return final

    def call(self, owner, version_id, duration, *, ok=True, created_at=None):
        call = ForwardCall(
            call_id=uuid4().hex,
            owner_id=owner,
            version_id=version_id,
            question="Test question",
            answer="Test answer" if ok else None,
            duration_ms=duration,
            status="ok" if ok else "error",
            error=None if ok else "agent_timeout",
            created_at=created_at or datetime.now(UTC),
        )
        self.forward.save_call(call)
        return call

    def history(self, owner, *, version_id=None, status=None, skip=0, limit=100):
        return self.forward.list_calls(
            owner, version_id=version_id, status=status, skip=skip, limit=limit
        )

    def test_migrations_and_constraints(self):
        tables = set(inspect(self.engine).get_table_names())
        self.assertTrue(
            {
                "users",
                "experiments",
                "agent_versions",
                "forward_history",
                "alembic_version",
            }
            <= tables
        )
        experiment_id = self.experiment(self.owner)
        with self.assertRaises(IntegrityError), self.sessions.begin() as session:
            session.execute(
                update(Experiment)
                .where(Experiment.id == UUID(experiment_id))
                .values(status="invalid")
            )
        snapshot = self.experiments.get_experiment(self.owner, experiment_id)
        self.assertEqual(snapshot.record.status, "running")
        with self.assertRaises(ExperimentUnavailable):
            self.experiments.create_pending(self.owner, CONFIG, snapshot.work_dir)
        with self.assertRaises(ExperimentUnavailable):
            self.experiments.create_pending(str(uuid4()), CONFIG, f"run-{uuid4().hex}")

    def test_register_login_and_seed(self):
        auth = AuthService(self.users, "test-secret-" + uuid4().hex)
        username = f"test-{uuid4().hex}"
        password = "test-password"
        user = auth.register(username, password)
        self.addCleanup(self.delete_user, user.id)
        account = self.users.find_by_username(username)
        self.assertNotEqual(account.password_hash, password)
        self.assertTrue(password_hash.verify(password, account.password_hash))
        for _ in range(2):
            self.assertEqual(auth.resolve_user(auth.login(username, password)), user)
        with self.assertRaises(UserAlreadyExists):
            auth.register(username, "another-password")
        with self.assertRaises(AuthenticationFailed):
            auth.login(username, "wrong-password")
        with patch.dict(
            os.environ, DEMO_USERNAME=username, DEMO_PASSWORD="other-password"
        ):
            seed()
        self.assertEqual(self.users.find_by_username(username), account)
        seeded_name = f"test-{uuid4().hex}"
        with patch.dict(os.environ, DEMO_USERNAME=seeded_name, DEMO_PASSWORD=password):
            seed()
            seeded = self.users.find_by_username(seeded_name)
            self.addCleanup(self.delete_user, seeded.id)
            seed()
        self.assertEqual(self.users.find_by_username(seeded_name), seeded)

    def test_running_checkpoints_and_partial_failure(self):
        experiment_id = self.experiment(self.owner, running=False)
        self.assertEqual(
            self.experiments.get_experiment(self.owner, experiment_id).record.status,
            "pending",
        )
        self.experiments.mark_running(self.owner, experiment_id)
        baseline = version("baseline", 0, "baseline", 0.5)
        candidate = version(
            "iteration_001", 1, None, None, evaluated=0, evaluation_status="running"
        )
        initial = self.checkpoint(
            self.owner, experiment_id, baseline, candidate, iteration=1
        )
        partial = replace(
            candidate,
            evaluation_status="failed",
            evaluated_questions=2,
            successful_questions=2,
            metrics={"fact_recall": MetricSummary(0.75, 2)},
            target_metric_value=0.75,
            evaluation_summary_path="run/partial_summary.json",
        )
        saved = self.checkpoint(
            self.owner, experiment_id, baseline, partial, iteration=1
        )
        self.assertEqual(saved.record.current_iteration, 1)
        self.assertEqual(saved.record.current_stage, "evaluator")
        self.assertEqual(saved.versions[1].version_id, initial.versions[1].version_id)
        self.assertEqual(
            saved.versions[1].parent_version_id, saved.versions[0].version_id
        )
        self.assertEqual(saved.versions[1].expected_questions, 4)
        self.experiments.mark_failed(self.owner, experiment_id, "pipeline_failed")
        failed = self.experiments.get_experiment(self.owner, experiment_id)
        self.assertEqual(failed.record.status, "failed")
        self.assertIsNotNone(failed.record.finished_at)
        self.assertEqual(failed.versions[1].evaluation_status, "failed")
        self.assertEqual(failed.versions[1].evaluated_questions, 2)
        self.assertEqual(
            failed.versions[1].result.metrics["fact_recall"], MetricSummary(0.75, 2)
        )
        with self.assertRaises(ExperimentUnavailable):
            self.checkpoint(self.owner, experiment_id, baseline)

    def test_complete_and_owner_isolation(self):
        finished = self.completed(self.owner)
        record = finished.record
        self.assertEqual(record.status, "completed")
        self.assertEqual(record.iterations_count, 1)
        self.assertEqual(record.final_metric_value, 0.75)
        self.assertEqual(record.final_version_id, finished.versions[1].version_id)
        self.assertEqual(record.improvement, 0.25)
        self.assertEqual(
            finished.versions[1].parent_version_id, finished.versions[0].version_id
        )
        self.assertEqual(finished.versions[1].evaluated_questions, 4)
        self.assertEqual(finished.skim_profile, PROFILE)
        self.assertIsNone(
            self.experiments.get_experiment(self.other, record.experiment_id)
        )
        self.assertIsNone(
            self.experiments.get_experiment_by_version(
                self.other, record.final_version_id
            )
        )
        self.assertEqual(
            self.experiments.get_experiment_by_version(
                self.owner, record.final_version_id
            ),
            finished,
        )
        self.experiment(self.owner, running=False)
        other_pending = self.experiment(self.other, running=False)
        self.experiments.mark_failed(self.owner, other_pending, "wrong-owner")
        self.assertEqual(
            self.experiments.get_experiment(self.other, other_pending).record.status,
            "pending",
        )
        items, total = self.experiments.list_experiments(
            self.owner,
            experiment_id=None,
            status="completed",
            target_metric="fact_recall",
            skip=0,
            limit=1,
        )
        self.assertEqual((items, total), ([record], 1))
        self.experiments.mark_failed(self.other, record.experiment_id, "wrong-owner")
        self.experiments.mark_failed(self.owner, record.experiment_id, "late-error")
        self.assertEqual(
            self.experiments.get_experiment(self.owner, record.experiment_id), finished
        )

    def test_restart_recovers_only_unfinished(self):
        finished = self.completed(self.owner)
        pending = self.experiment(self.owner, running=False)
        running = self.experiment(self.other)
        baseline = version(
            "baseline", 0, "baseline", None, evaluated=0, evaluation_status="running"
        )
        snapshot = self.checkpoint(self.other, running, baseline)
        self.experiments.fail_interrupted()
        self.experiments.fail_interrupted()
        for owner, experiment_id in ((self.owner, pending), (self.other, running)):
            recovered = self.experiments.get_experiment(owner, experiment_id)
            self.assertEqual(recovered.record.status, "failed")
            self.assertEqual(recovered.record.error, "interrupted")
            self.assertIsNotNone(recovered.record.finished_at)
        recovered = self.experiments.get_experiment(self.other, running)
        self.assertEqual(
            recovered.versions[0].version_id, snapshot.versions[0].version_id
        )
        self.assertEqual(recovered.versions[0].evaluation_status, "failed")
        self.assertEqual(
            self.experiments.get_experiment(self.owner, finished.record.experiment_id),
            finished,
        )

    def test_forward_history_statistics_and_clear(self):
        first = self.completed(self.owner)
        other = self.completed(self.other)
        v1, v2 = [v.version_id for v in first.versions]
        now = datetime.now(UTC)
        one = self.call(self.owner, v1, 100, created_at=now)
        two = self.call(self.owner, v2, 300, created_at=now + timedelta(seconds=1))
        error = self.call(
            self.owner, v1, 999, ok=False, created_at=now + timedelta(seconds=2)
        )
        self.call(self.other, other.record.final_version_id, 777)
        self.forward.save_call(one)
        self.assertEqual(self.history(self.owner).items, (error, two, one))
        page = self.history(self.owner, version_id=v1, skip=1, limit=1)
        self.assertEqual((page.total, page.items), (2, (one,)))
        self.assertEqual(self.history(self.owner, status="error").items, (error,))
        self.assertEqual(
            self.history(self.owner, version_id=other.record.final_version_id).total, 0
        )
        with self.assertRaises(ExperimentUnavailable):
            self.forward.save_call(
                replace(one, call_id=uuid4().hex, owner_id=self.other)
            )
        stats = self.forward.get_stats(self.owner)
        self.assertEqual(
            (stats.count, stats.success_count, stats.error_count), (3, 2, 1)
        )
        for actual, expected in zip(
            (stats.mean_ms, stats.p50_ms, stats.p90_ms, stats.p95_ms, stats.p99_ms),
            (200, 200, 280, 290, 298),
            strict=True,
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(self.forward.delete_calls(self.owner), 3)
        self.assertEqual(self.forward.delete_calls(self.owner), 0)
        self.assertEqual(
            self.forward.get_stats(self.owner),
            ForwardStats(0, 0, 0, None, None, None, None, None),
        )
        self.assertEqual(self.forward.get_stats(self.other).count, 1)
        self.assertEqual(
            self.experiments.get_experiment(self.owner, first.record.experiment_id),
            first,
        )
        self.call(self.owner, v1, 999, ok=False)
        self.assertEqual(
            self.forward.get_stats(self.owner),
            ForwardStats(1, 0, 1, None, None, None, None, None),
        )

    def test_cascade_experiment_and_user(self):
        first = self.completed(self.owner)
        second = self.completed(self.owner)
        third = self.completed(self.other)
        for experiment in (first, second, third):
            self.call(experiment.owner_id, experiment.record.final_version_id, 100)
        with self.sessions.begin() as session:
            session.execute(
                delete(Experiment).where(
                    Experiment.id == UUID(first.record.experiment_id)
                )
            )
        with self.sessions() as session:
            self.assertIsNone(
                session.get(AgentVersion, UUID(first.record.final_version_id))
            )
        self.assertEqual(self.history(self.owner).total, 1)
        self.delete_user(self.owner)
        with self.sessions() as session:
            self.assertIsNone(
                session.get(Experiment, UUID(second.record.experiment_id))
            )
            self.assertIsNone(
                session.get(AgentVersion, UUID(second.record.final_version_id))
            )
            self.assertEqual(
                session.scalars(
                    select(ForwardHistory).where(
                        ForwardHistory.owner_id == UUID(self.owner)
                    )
                ).all(),
                [],
            )
        self.assertEqual(self.history(self.other).total, 1)
        self.assertEqual(
            self.experiments.get_experiment(self.other, third.record.experiment_id),
            third,
        )
