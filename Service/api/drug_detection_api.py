from fastapi import UploadFile, File, APIRouter, HTTPException
from Service.model_service.detection_new import blind_algo
from Service.common.image_input import read_upload
from Service.common.safety import InferenceBusy, InferenceTimeout
import logging

logger = logging.getLogger(__name__)

drug_router = APIRouter(prefix = "/drug_detection",
                        tags = ['drug_detection']
                        )

@drug_router.post("/detect")
async def drug_api(
    file: UploadFile = File(...)
):
    try:
        image_bytes = await read_upload(file)
        
        result = await blind_algo.image_processing(
            image_bytes=image_bytes,
            glasses_mode="Drug_detection",
        )
        return result.model_dump()
    except HTTPException:
        raise
    except InferenceBusy as exc:
        raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "1"}) from exc
    except InferenceTimeout as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Drug detection failed")
        raise HTTPException(status_code=500, detail="Drug detection failed") from exc
