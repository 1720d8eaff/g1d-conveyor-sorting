"""Render the exact same H1 articulated geometry used by the contact world."""
import copy
import xml.etree.ElementTree as ET
import numpy as np

from .conveyor_sim import _ConveyorScene
from .conveyor_hand_scene import ArticulatedConveyorScene
from .conveyor_hand_model import ArticulatedH1Hand
from .rh56h1_physics import augment_contact_hand, load_physics_config


class ContactH1Visual(ArticulatedH1Hand):
    def __init__(self, model, root):
        super().__init__(model)
        cfg = load_physics_config(root)
        self.joint_names = ['left_h1_'+j['name'] for j in cfg['joints']]
        self._addresses = np.array([int(model.joint(n).qposadr[0]) for n in self.joint_names])
        self._closed = np.array([j['closed'] for j in cfg['joints']])
        self.metadata.update(name='G1-D + original RH56H1 CAD, six-drive contact simulation',
            contact_dynamics=True, model_joint_count=len(self.joint_names), actuator_count=6,
            kinematics_verified=False, parameters_verified=False,
            joint_axes_basis='Four long fingers use source CAD cylinder axes; fused thumb uses two approximate axes. Couplings and device-angle mapping are simulation fits, not physical calibration.',
            inertia_basis=cfg['inertia_basis'], unused_fingers='Six independent drive channels; right hand remains static',
            limitations=copy.deepcopy(cfg['limitations']))


class ContactConveyorScene(ArticulatedConveyorScene):
    def __init__(self, root):
        _ConveyorScene.__init__(self, root)
        self.hand = ContactH1Visual(self.model, root)
        self.metadata['hands'] = self.hand.metadata
        self.metadata['model_joint_count'] = self.model.njnt

    def _scene_xml(self, source):
        xml = ET.fromstring(_ConveyorScene._scene_xml(self, source))
        augment_contact_hand(xml, self.root, dynamics=False)
        xml.find(".//site[@name='conveyor_tcp']").set('size', '.003')
        xml.find(".//geom[@name='conveyor_target']").set('size', '.004')
        return ET.tostring(xml, encoding='unicode')
