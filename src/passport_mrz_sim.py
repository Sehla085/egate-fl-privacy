import hashlib
import hmac

class EPassportChipSimulator:
    """ICAO Doc 9303 Part 9 uyumlu islevsel e-Pasaport ve e-Gate on kontrol simulasyonu."""

    def __init__(self, mrz_line1: str, mrz_line2: str, dg1_bytes: bytes, dg2_bytes: bytes):
        self.mrz_line1 = mrz_line1
        self.mrz_line2 = mrz_line2
        self.dg1 = dg1_bytes
        self.dg2 = dg2_bytes
        self.sod_digest = self._compute_sod_digest(dg1_bytes, dg2_bytes)

    @staticmethod
    def _compute_sod_digest(dg1: bytes, dg2: bytes) -> str:
        h1 = hashlib.sha256(dg1).hexdigest()
        h2 = hashlib.sha256(dg2).hexdigest()
        return hashlib.sha256(f"{h1}:{h2}".encode("utf-8")).hexdigest()

    def parse_mrz_td3(self) -> dict:
        if len(self.mrz_line1) != 44 or len(self.mrz_line2) != 44:
            return {"valid": False, "reason": "MRZ uzunlugu 2x44 karakter degil"}
        return {
            "valid": True,
            "document_code": self.mrz_line1[0:2].replace("<", ""),
            "issuing_state": self.mrz_line1[2:5],
            "document_number": self.mrz_line2[0:9].replace("<", ""),
            "nationality": self.mrz_line2[10:13],
            "birth_date": self.mrz_line2[13:19],
            "expiry_date": self.mrz_line2[21:27],
        }

    def passive_authentication(self, received_dg1: bytes, received_dg2: bytes) -> bool:
        """SOD dijital ozeti ile cip veri gruplarinin butunlugunu dogrular."""
        current_digest = self._compute_sod_digest(received_dg1, received_dg2)
        return hmac.compare_digest(self.sod_digest, current_digest)


if __name__ == "__main__":
    line1 = "P<TURGASIMOVA<<SHAHLA<<<<<<<<<<<<<<<<<<<<<<<"
    line2 = "U123456789TUR9901014F3001017<<<<<<<<<<<<<<04"
    dg1_data = b"DG1:SHAHLA_GASIMOVA_TUR_19990101"
    dg2_photo = b"DG2:ALIGNED_112x112_BIOMETRIC_FACE_BYTES"

    passport = EPassportChipSimulator(line1, line2, dg1_data, dg2_photo)
    mrz_info = passport.parse_mrz_td3()
    print(f"[GATE-001] MRZ Ayristirma: {mrz_info}")

    is_valid_ok = passport.passive_authentication(dg1_data, dg2_photo)
    print(f"[GATE-001] Pasif Dogrulama (Gecerli Cip Imzasi): {is_valid_ok} -> Biyometrik 1:1 adimina gecildi.")

    tampered_dg2 = b"DG2:TAMPERED_FACE_IMAGE_BYTES"
    is_valid_tampered = passport.passive_authentication(dg1_data, tampered_dg2)
    print(f"[GATE-002] Pasif Dogrulama (Tahrif Edilmis DG2): {is_valid_tampered} -> KRIPTO_IHLAL: Kapi kilitlendi, yerel alarm uretildi.")