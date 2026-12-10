import textwrap


def _pdf_text(value):
    value = str(value).encode("ascii", "replace").decode("ascii")
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_analysis_pdf(analysis):
    """Build a small dependency-free PDF with only stored, verified record data."""
    joint_localizer = analysis.model_version.startswith("casia1-comofod-mobilenetv2")
    binary_classifier = analysis.model_version.startswith((
        "casia1-mobilenetv2", "casia1-comofod-mobilenetv2"
    ))
    if analysis.model_available:
        model_status = f"Connected ({analysis.model_version or 'trained model'})"
        if binary_classifier:
            confidence = f"{analysis.confidence_score:.1f}% raw softmax class score" if analysis.confidence_score is not None else "Not available"
            forgery_type = analysis.get_forgery_type_display() or "Not predicted by binary classifier"
            if joint_localizer:
                localization = (
                    "Generated at default 0.5 threshold; view overlay in the private app"
                    if analysis.heatmap else "No mask pixels passed the default 0.5 threshold"
                )
            else:
                localization = "Not trained: CASIA 1.0 Gt masks unavailable"
        else:
            confidence = (
                f"{analysis.confidence_score:.1f}% calibrated class score"
                if analysis.confidence_score is not None else "Not available"
            )
            forgery_type = analysis.get_forgery_type_display() or "Not available"
            localization = "Generated; view overlay in the private app" if analysis.heatmap else "No thresholded map generated"
    else:
        model_status = "Not configured"
        confidence = "Not available"
        forgery_type = "Not available"
        localization = "Not available"
    lines = [
        ("DOCTORED IMAGE", 19),
        ("Image analysis report", 12),
        ("", 10),
        (f"Report ID: DI-{analysis.pk:06d}", 10),
        (f"Image: {analysis.original_filename}", 10),
        (f"Uploaded: {analysis.created_at:%d %b %Y, %H:%M UTC}", 10),
        (f"File size: {analysis.file_size / (1024 * 1024):.2f} MB", 10),
        (f"Classification: {'Genuine' if binary_classifier and analysis.status == 'original' else analysis.get_status_display()}", 11),
        ("", 10),
        (f"Model status: {model_status}", 10),
        (f"Confidence: {confidence}", 10),
        (f"Forgery type: {forgery_type}", 10),
        (f"Localization / heatmap: {localization}", 10),
        ("", 10),
    ]
    if not analysis.model_available:
        lines.extend([
            ("No authenticity prediction was generated for this image.", 10),
            ("A trained image forgery detection model is not connected.", 10),
        ])
    elif analysis.status == "inconclusive":
        lines.append(("The top class score did not meet its validation-selected threshold.", 10))
    elif binary_classifier:
        lines.append(("This binary result does not identify a forgery type or tampered pixels.", 10))
        lines.append(("Its raw softmax score is not calibrated and is not a guarantee of correctness.", 10))
    else:
        lines.append(("Model confidence is not a guarantee of prediction correctness.", 10))
    content = ["BT\n48 746 Td\n"]
    first = True
    for text, size in lines:
        wrapped = textwrap.wrap(text, width=78) or [""]
        for line in wrapped:
            if not first:
                content.append("0 -25 Td\n")
            content.append(f"/F1 {size} Tf ({_pdf_text(line)}) Tj\n")
            first = False
    content.append("ET\n")
    stream = "".join(content).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"endstream",
    ]
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode("ascii"))
        output.extend(obj)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF".encode("ascii")
    )
    return bytes(output)
