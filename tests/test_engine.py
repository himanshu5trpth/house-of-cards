"""Unit tests for the House of Cards neurosymbolic engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from house_of_cards.engine import (
    Availability,
    audit_redundancy,
    compute_minimal_cut_sets,
    get_demo_topology,
    kleene_and,
    kleene_or,
    kleene_quorum,
    map_topology,
    parse_kubernetes_manifests,
    parse_topology_text,
    propagate_kleene,
    rank_mitigations,
    simulate_collapse,
)


class TestKleeneAndEngine(unittest.TestCase):
    def test_kleene_three_valued_operators(self) -> None:
        self.assertEqual(kleene_and(Availability.HEALTHY, Availability.UNKNOWN), Availability.UNKNOWN)
        self.assertEqual(kleene_and(Availability.FAILED, Availability.UNKNOWN), Availability.FAILED)
        self.assertEqual(kleene_or(Availability.HEALTHY, Availability.UNKNOWN), Availability.HEALTHY)
        self.assertEqual(
            kleene_quorum([Availability.HEALTHY, Availability.HEALTHY, Availability.FAILED], 2),
            Availability.HEALTHY,
        )
        self.assertEqual(
            kleene_quorum([Availability.HEALTHY, Availability.FAILED, Availability.FAILED], 2),
            Availability.FAILED,
        )
        self.assertEqual(
            kleene_quorum([Availability.HEALTHY, Availability.UNKNOWN, Availability.FAILED], 2),
            Availability.UNKNOWN,
        )

    def test_cyclic_topology_monotone_convergence(self) -> None:
        yaml_text = """
name: cyclic-pair
top_events: [svc-a]
nodes:
  - id: svc-a
    depends_on: [svc-b]
    critical: true
  - id: svc-b
    depends_on: [svc-a]
"""
        graph = parse_topology_text(yaml_text)
        res_ok = propagate_kleene(graph)
        self.assertEqual(res_ok["top_events_status"]["svc-a"], "HEALTHY")

        res_fail = propagate_kleene(graph, failed_cards=["node:svc-b"])
        self.assertEqual(res_fail["node_states"]["svc-a"], "FAILED")
        self.assertLessEqual(res_fail["converged_steps"], 4)

    def test_docker_compose_parsing_with_shared_volume(self) -> None:
        compose = """
services:
  gateway:
    depends_on:
      - worker
    networks:
      - edge
  worker:
    deploy:
      replicas: 3
    volumes:
      - shared_tokens:/var/tokens
    networks:
      - edge
"""
        graph = parse_topology_text(compose, source_name="docker-compose.yml")
        self.assertIn("worker", graph.nodes)
        self.assertEqual(graph.nodes["worker"].replicas, 3)
        self.assertEqual(graph.nodes["worker"].quorum_k, 2)
        audit = audit_redundancy(graph)
        self.assertEqual(audit["min_cut_order"], 1)
        self.assertTrue(any("volume:shared_tokens" in f["joker_card"] or "network:edge" in f["joker_card"] for f in audit["false_redundancies"]))

    def test_demo_false_redundancy_and_fortify(self) -> None:
        demo = get_demo_topology()
        mapping = map_topology(demo, seed=42)
        self.assertGreaterEqual(mapping["node_count"], 10)

        audit = audit_redundancy(demo)
        self.assertEqual(audit["min_cut_order"], 1)
        self.assertGreaterEqual(len(audit["false_redundancies"]), 1)
        joker_cards = {f["joker_card"] for f in audit["false_redundancies"]}
        self.assertIn("substrate:cache:token-signing", joker_cards)

        mcs = compute_minimal_cut_sets(demo)
        self.assertTrue(any(c.order == 1 and "substrate:cache:token-signing" in c.cards for c in mcs))

        collapse = simulate_collapse(demo, shock_cards=["substrate:cache:token-signing"])
        self.assertIn("api-gateway", collapse["top_events_collapsed"])
        self.assertGreater(collapse["final_failed_pct"], 30.0)

        fortify = rank_mitigations(demo)
        self.assertGreaterEqual(len(fortify["mitigations"]), 2)
        best = fortify["mitigations"][0]
        self.assertGreater(best["after_min_order"], best["before_min_order"])


class TestKubernetesManifests(unittest.TestCase):
    def test_multidoc_deployment_service_and_shared_substrates(self) -> None:
        manifest = """\
apiVersion: v1
kind: ConfigMap
metadata:
  name: web-config
data:
  key: value
---
apiVersion: v1
kind: Secret
metadata:
  name: web-secret
stringData:
  password: hunter2
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: web-data
spec:
  accessModes:
    - ReadWriteOnce
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
  labels:
    app: web
spec:
  replicas: 3
  selector:
    matchLabels:
      app: web
  template:
    metadata:
      labels:
        app: web
    spec:
      nodeSelector:
        kubernetes.io/os: linux
        topology.kubernetes.io/zone: us-east-1a
      containers:
        - name: web
          image: nginx
          envFrom:
            - configMapRef:
                name: web-config
            - secretRef:
                name: web-secret
          env:
            - name: PASSWORD
              valueFrom:
                secretKeyRef:
                  name: web-secret
                  key: password
            - name: CONFIG_KEY
              valueFrom:
                configMapKeyRef:
                  name: web-config
                  key: key
          volumeMounts:
            - name: data
              mountPath: /data
      imagePullSecrets:
        - name: registry-secret
      volumes:
        - name: data
          persistentVolumeClaim:
            claimName: web-data
        - name: config
          configMap:
            name: web-config
        - name: secret
          secret:
            secretName: web-secret
---
apiVersion: v1
kind: Service
metadata:
  name: web-public
spec:
  selector:
    app: web
  ports:
    - port: 80
      targetPort: 8080
"""
        original = manifest
        graph = parse_kubernetes_manifests(manifest, source_name="k8s.yaml")
        self.assertEqual(manifest, original)

        web = graph.nodes["web"]
        self.assertEqual(web.kind, "quorum")
        self.assertEqual(web.replicas, 3)
        self.assertEqual(web.quorum_k, 2)
        self.assertEqual(len(web.quorum_members), 3)
        self.assertTrue(web.nominal_ha)

        member_ids = set(web.quorum_members)
        shared = {
            "configmap:web-config",
            "secret:web-secret",
            "secret:registry-secret",
            "pvc:web-data",
            "region:us-east-1a",
            "node-selector:kubernetes.io/os=linux",
        }
        for member_id in member_ids:
            member = graph.nodes[member_id]
            self.assertEqual(member.kind, "replica")
            for sub_id in shared:
                self.assertIn(sub_id, member.substrates)
                self.assertIn(sub_id, web.substrates)
                self.assertIn(member_id, graph.substrates[sub_id].members)

        self.assertEqual(set(graph.substrates["configmap:web-config"].members), member_ids)
        self.assertEqual(set(graph.substrates["secret:web-secret"].members), member_ids)
        self.assertEqual(set(graph.substrates["pvc:web-data"].members), member_ids)
        self.assertEqual(set(graph.substrates["region:us-east-1a"].members), member_ids)

        service = graph.nodes["web-public"]
        self.assertEqual(service.kind, "service")
        self.assertEqual(service.depends_on, ["web"])
        self.assertTrue(service.critical)
        self.assertIn("web-public", graph.top_events)

    def test_statefulset_replica_quorum_and_volume_claim_templates(self) -> None:
        manifest = """\
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: db
spec:
  serviceName: db
  replicas: 3
  selector:
    matchLabels:
      app: db
  template:
    metadata:
      labels:
        app: db
    spec:
      nodeSelector:
        zone: us-east-1b
      containers:
        - name: db
          image: postgres
          volumeMounts:
            - name: data
              mountPath: /var/lib/postgresql/data
  volumeClaimTemplates:
    - metadata:
        name: data
      spec:
        accessModes:
          - ReadWriteOnce
---
apiVersion: v1
kind: Service
metadata:
  name: db
spec:
  selector:
    app: db
"""
        graph = parse_topology_text(manifest, source_name="db.yaml")

        db = graph.nodes["db"]
        self.assertEqual(db.kind, "quorum")
        self.assertEqual(db.replicas, 3)
        self.assertEqual(db.quorum_k, 2)
        self.assertEqual(len(db.quorum_members), 3)
        self.assertEqual(set(db.quorum_members), {"db-r1", "db-r2", "db-r3"})

        members = set(db.quorum_members)
        self.assertTrue(members.issubset(set(graph.nodes)))
        self.assertIn("region:us-east-1b", db.substrates)
        self.assertEqual(set(graph.substrates["region:us-east-1b"].members), members)

        for ordinal, member_id in enumerate(db.quorum_members):
            claim_id = f"pvc:data-db-{ordinal}"
            self.assertIn(claim_id, graph.nodes[member_id].substrates)
            self.assertEqual(graph.substrates[claim_id].members, [member_id])

        service = graph.nodes["service/db"]
        self.assertEqual(service.depends_on, ["db"])

    def test_kubernetes_flow_mapping_and_block_scalar_fields(self) -> None:
        graph = parse_kubernetes_manifests(
            """\
apiVersion: apps/v1
kind: Deployment
metadata: {name: web}
spec:
  replicas: 1
  template:
    metadata: {labels: {app: web}}
    spec:
      nodeSelector: {kubernetes.io/os: linux}
      containers:
        - name: web
          image: nginx
          args:
            - |
              echo hello
              ---
              echo world
      volumes:
        - name: config
          configMap: {name: web-config}
---
apiVersion: v1
kind: Service
metadata: {name: web-public}
spec:
  selector: {app: web}
"""
        )
        self.assertIn("configmap:web-config", graph.nodes["web"].substrates)
        self.assertIn("node-selector:kubernetes.io/os=linux", graph.nodes["web"].substrates)
        self.assertEqual(graph.nodes["web-public"].depends_on, ["web"])

    def test_kubernetes_single_replica_workload(self) -> None:
        graph = parse_kubernetes_manifests(
            """\
apiVersion: apps/v1
kind: Deployment
metadata:
  name: solo
spec:
  template:
    spec:
      containers:
        - name: app
          image: nginx
"""
        )
        solo = graph.nodes["solo"]
        self.assertEqual(solo.kind, "service")
        self.assertEqual(solo.replicas, 1)
        self.assertEqual(solo.quorum_k, 1)
        self.assertEqual(solo.quorum_members, [])
        self.assertEqual(graph.top_events, ["solo"])


if __name__ == "__main__":
    unittest.main()
