#!/usr/bin/env python3
"""
BATCH TEST - Test dual-model detector su immagini esistenti
Testa bbox ultra-precisi con crop ratio correction
"""
import cv2
import argparse
from pathlib import Path
from tqdm import tqdm
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.inference.dual_model_detector import DualModelDetector


def main():
    parser = argparse.ArgumentParser(description="Batch test su immagini")
    parser.add_argument("--data-dir", default="src/data", help="Directory immagini")
    parser.add_argument("--model-dir", default="src/model", help="Directory modelli")
    parser.add_argument("--out-dir", default="src/outputs/batch_test", help="Output")
    parser.add_argument("--hef-pallet", default="pallet_seg.hef")
    parser.add_argument("--hef-barcode", default="barcode_det.hef")
    parser.add_argument("--conf-pallet", type=float, default=0.30)
    parser.add_argument("--conf-barcode", type=float, default=0.15)
    parser.add_argument("--read-text", action="store_true", help="OCR barcode")
    parser.add_argument("--correct-aspect", action="store_true", default=True,
                        help="Crop ratio correction (default: True)")
    parser.add_argument("--extensions", nargs='+', default=['.jpg', '.jpeg', '.png'],
                        help="Estensioni immagini")
    args = parser.parse_args()

    # Setup paths
    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Find images
    print(f"\n[Search] Cerco immagini in: {data_dir}")
    image_files = []
    for ext in args.extensions:
        image_files.extend(data_dir.glob(f"*{ext}"))

    if not image_files:
        print(f"❌ Nessuna immagine trovata in {data_dir}")
        return

    print(f"✅ Trovate {len(image_files)} immagini\n")

    # Load detector
    print("[Setup] Caricamento dual-model detector...")
    detector = DualModelDetector(
        pallet_hef=str(model_dir / args.hef_pallet),
        barcode_hef=str(model_dir / args.hef_barcode),
        conf_pallet=args.conf_pallet,
        conf_barcode=args.conf_barcode,
        correct_aspect=args.correct_aspect
    )

    print("\n" + "=" * 60)
    print("🧪 BATCH TEST - Dual Model Detector")
    print("=" * 60)
    print(f"Immagini:         {len(image_files)}")
    print(f"Conf pallet:      {args.conf_pallet}")
    print(f"Conf barcode:     {args.conf_barcode}")
    print(f"OCR barcode:      {args.read_text}")
    print(f"Aspect correction: {args.correct_aspect}")
    print(f"Output:           {out_dir}")
    print("=" * 60 + "\n")

    # Stats
    total_pallets = 0
    total_barcodes = 0
    total_matches = 0

    # Process images
    for img_path in tqdm(image_files, desc="Processing"):
        try:
            # Load image
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"⚠️ Errore caricamento: {img_path.name}")
                continue

            # Detection
            results = detector.detect(img, read_barcode_text=args.read_text)

            # Stats
            n_pallets = len(results['pallets'])
            n_barcodes = len(results['barcodes'])
            n_matches = sum(1 for m in results['matches'] if m['pallet'])

            total_pallets += n_pallets
            total_barcodes += n_barcodes
            total_matches += n_matches

            # Draw results
            annotated = detector.draw_results(img, results, show_stats=True)

            # Save
            out_path = out_dir / img_path.name
            cv2.imwrite(str(out_path), annotated)

            # Print dettagli
            if n_pallets > 0 or n_barcodes > 0:
                print(f"\n  {img_path.name:40s} → P:{n_pallets:2d} B:{n_barcodes:2d} M:{n_matches:2d}")

                # Dettagli barcode con testo
                if args.read_text and n_barcodes > 0:
                    for match in results['matches']:
                        text = match.get('text', 'N/A')
                        if text not in ['Not readable', 'Error', 'Invalid bbox']:
                            print(f"    └─ Barcode: {text}")

        except Exception as e:
            print(f"\n❌ Errore elaborazione {img_path.name}: {e}")
            continue

    # Final stats
    print("\n" + "=" * 60)
    print("📊 STATISTICHE FINALI")
    print("=" * 60)
    print(f"Immagini processate:  {len(image_files)}")
    print(f"Pallet rilevati:      {total_pallets}")
    print(f"Barcode rilevati:     {total_barcodes}")
    print(f"Match B→P:            {total_matches}")
    print(f"Media pallet/img:     {total_pallets / len(image_files):.1f}")
    print(f"Media barcode/img:    {total_barcodes / len(image_files):.1f}")
    print("=" * 60)
    print(f"\n✅ Output salvato in: {out_dir}\n")

    detector.close()


if __name__ == "__main__":
    main()
