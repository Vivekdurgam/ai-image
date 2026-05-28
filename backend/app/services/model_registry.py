from functools import cached_property

from ..config import get_settings


class ModelRegistry:
    def __init__(self) -> None:
        self.settings = get_settings()

    def warm_up_light_models(self) -> None:
        _ = self.face_mesh

    @cached_property
    def retinaface(self):
        from retinaface import RetinaFace

        return RetinaFace

    @cached_property
    def insightface(self):
        from insightface.app import FaceAnalysis

        providers = [self.settings.insightface_provider]
        app = FaceAnalysis(name="buffalo_l", providers=providers)
        app.prepare(ctx_id=self.settings.insightface_ctx_id, det_size=(960, 960))
        return app

    @cached_property
    def scrfd(self):
        """InsightFace's SCRFD detector is used when available.

        The app package already exposes SCRFD through FaceAnalysis. Keeping this
        property explicit lets the detection pipeline prefer SCRFD while still
        falling back cleanly on environments where the model download/runtime is
        not available.
        """

        return self.insightface

    @cached_property
    def face_restorer(self):
        """Optional GFPGAN/CodeFormer-style enhancer hook.

        Production deployments can attach a compatible restorer object here via
        dependency injection or monkey patching. Local/dev installs should not
        fail just because heavy restoration weights are absent.
        """

        return None

    @cached_property
    def super_resolution(self):
        """Optional Real-ESRGAN-style enhancer hook."""

        return None

    @cached_property
    def face_mesh(self):
        import mediapipe as mp

        if not hasattr(mp, "solutions"):
            return None

        return mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.35,
        )

    @cached_property
    def selfie_segmentation(self):
        import mediapipe as mp
        if not hasattr(mp, "solutions"):
            return None
        # model_selection=1 is the landscape model, 0 is the general model. 0 is better for portraits.
        return mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)

    @property
    def deepface(self):
        from deepface import DeepFace

        return DeepFace


model_registry = ModelRegistry()
