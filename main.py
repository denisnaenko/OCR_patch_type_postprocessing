import re
import cv2
from ppocronnx.predict_system import TextSystem

def ocr_result_postprocess(ocr_detections: list, patch_type: str, min_score: float = 0.5) -> bool:
    """
    Проверяет, соответствует ли распознанный OCR текст ожидаемому типу пластыря.
    
    Args:
        ocr_detections: [{'text': 'R-10', 'score': 0.98}, ...]
        patch_type: строка поиска (например, 'R10', 'RAD 120')
        min_score: минимальная уверенность OCR (0.0 - 1.0)
    """
    
    # Таблица для исправления типичных ошибок OCR (символы похожие на ноль)
    _OCR0 = str.maketrans("OoQqDdGg", "00000000")

    # Регулярные выражения для нормализации разных форматов
    _R_RE = re.compile(r"^[RBP][-\s]?(?P<num>\d{2,3})[^0-9]*$", re.IGNORECASE)
    _RAD_RE = re.compile(r"[R2Z]?A[DG]\s*1(?P<d2>[24])(?P<d3>[0-9OoQqDdGg])\s*(?:T[LIEi1l]?)?", re.IGNORECASE)
    _RS_RE = re.compile(r"[RBP][S8][-\s]?(?P<num>\d{2,5})", re.IGNORECASE)

    def _normalize(tok: str):
        if not tok:
            return None
        
        # 1. Формат RAD
        m_rad = _RAD_RE.search(tok)
        if m_rad:
            d3 = m_rad.group("d3").upper().translate(_OCR0)
            if d3.isdigit():
                # Используем двойные кавычки снаружи, чтобы внутри работали одинарные 'd2'
                num = int(f"1{m_rad.group('d2')}{d3}")
                return f"RAD {num} TL"

        # 2. Формат RS
        m_rs = _RS_RE.search(tok)
        if m_rs:
            raw = m_rs.group("num")
            for length in (3, 2):
                if len(raw) >= length:
                    return f"RS-{int(raw[:length])}"

        # 3. Формат R
        m_r = _R_RE.match(tok)
        if m_r:
            return f"R-{int(m_r.group('num'))}"

        return None

    # Предварительно нормализуем то, что мы ищем
    expected = (
        _normalize(patch_type) 
        or _normalize(patch_type + "TL") 
        or patch_type.strip()
    )

    # Оставляем только уверенные результаты OCR
    valid_items = [item for item in ocr_detections if item.get('score', 0) >= min_score]

    # Основной цикл поиска
    for i, item in enumerate(valid_items):
        current_text = item['text'].strip()
        
        # Проверка текущего токена
        if _normalize(current_text) == expected:
            return True

        # Проверка склейки: текущий ('RAD') + следующий ('120')
        if re.match(r"^[R2Z]?A[DG]$", current_text, re.IGNORECASE) and i + 1 < len(valid_items):
            next_text = valid_items[i + 1]['text'].strip()
            if _normalize(current_text + next_text) == expected:
                return True

    return False

if __name__ == '__main__':
    text_sys = TextSystem()
    
    TIRE_PATCH_TYPE = 'R-10'
    img_path = "patch_R-10.jpg"

    img = cv2.imread(img_path)
    ocr_results = text_sys.detect_and_ocr(img)
    ocr_detected_text = [{"text": b.ocr_text, "score": round(float(b.score), 4)} for b in ocr_results]
    
    # ocr_detected_text = [
    #   {'text': 'OROSSVIK', 'score': 0.9001}, 
    #   {'text': 'R-10', 'score': 0.8644}, 
    #   {'text': '55X75MM', 'score': 0.8926}
    # ]
    
    is_ocr_valid = ocr_result_postprocess(ocr_detected_text, TIRE_PATCH_TYPE)
    print(is_ocr_valid)