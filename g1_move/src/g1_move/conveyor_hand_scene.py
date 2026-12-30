"""Conveyor-only articulation of the existing RH56H1 CAD assembly."""
from __future__ import annotations

from .conveyor_sim import _ConveyorScene
from .conveyor_hand_model import augment_hand, ArticulatedH1Hand


class ArticulatedConveyorScene(_ConveyorScene):
    def __init__(self, root):
        super().__init__(root)
        self.hand = ArticulatedH1Hand(self.model)
        self.metadata['hands'] = self.hand.metadata
        self.metadata['model_joint_count'] = self.model.njnt

    def _scene_xml(self, source):
        import xml.etree.ElementTree as ET
        xml = ET.fromstring(super()._scene_xml(source))
        augment_hand(xml, self.root)
        # Keep the control-point marker from obscuring the real hand in closeup.
        xml.find(".//site[@name='conveyor_tcp']").set('size', '.003')
        xml.find(".//geom[@name='conveyor_target']").set('size', '.004')
        return ET.tostring(xml, encoding='unicode')

    def sync_hand_positions(self, data):
        positions = {name: float(data.qpos[self._addresses[name]]) for name in self.hand.joint_names}
        with self._lock:
            self._positions.update(positions)
