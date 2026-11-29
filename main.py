import csv
import logging
import mimetypes
import os
import re

import fitz  # PyMuPDF
import ftfy
import mammoth
import mistune
import trafilatura
from charset_normalizer import from_bytes
from google import genai
from selectolax.parser import HTMLParser

from parser_router import route_and_parse

logger = logging.getLogger(__name__)


class DataTransferLayer:
    def __init__(self):
        self.md_parser = mistune.create_markdown(renderer='ast')

        # Initialize modern Google GenAI Client.
        # Automatically gathers the GEMINI_API_KEY environment variable.
        # A missing key must not stop the local/app boot: only multimodal
        # routes need it, and those report a clear error at call time.
        try:
            self.client = genai.Client()
        except Exception as exc:
            logger.warning("Gemini client not initialised (%s). Set GEMINI_API_KEY "
                           "to enable multimodal routes.", exc)
            self.client = None
        self.model_name = 'gemini-3.5-flash'

    def _normalize_text(self, raw_bytes: bytes) -> str:
        """Determines binary charset encoding and repairs corrupted text formats."""
        suggestion = from_bytes(raw_bytes).best()
        encoding = suggestion.encoding if suggestion else 'utf-8'
        decoded_text = raw_bytes.decode(encoding, errors='ignore')
        return ftfy.fix_text(decoded_text)

    def _clean_for_voice(self, text: str) -> str:
        """Strips markdown syntax and flattens structures for Text-to-Speech delivery."""
        text = re.sub(r'!?\[([^\]]+)\]\([^)]+\)', r'\1', text)
        text = re.sub(r'https?://\S+', '', text)
        text = re.sub(r'^#+\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'[*_~`]+', '', text)
        text = re.sub(r'^[\s|:-]+$', '', text, flags=re.MULTILINE)
        text = text.replace('|', ', ')
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n\s*\n+', '\n\n', text)
        return text.strip()

    def parse_pdf(self, file_path: str, on_page=None) -> str:
        """Route every PDF page through the tiered parser, then add links.

        The old whole-file PyMuPDF pass is replaced by ``route_and_parse``:
        mixed PDFs now get a different parser per page. Existing text/link
        output is preserved, and the previous Gemini fallback still runs if
        every parser together produced almost no text.
        """
        document = route_and_parse(file_path, on_page=on_page)
        raw_text = document.combined_text

        hyperlinks = set()
        with fitz.open(file_path) as doc:
            for page in doc:
                for link in page.get_links():
                    if 'uri' in link:
                        hyperlinks.add(link['uri'])

        if hyperlinks:
            raw_text += "\n\n[Extracted Document Hyperlinks]:\n" + "\n".join(
                f"- {url}" for url in sorted(hyperlinks)
            )

        if len(raw_text.strip()) < 50:
            logger.warning(
                "PDF %s produced almost no text — falling back to the "
                "existing Gemini multimodal path.", file_path
            )
            raw_text += "\n" + self.parse_via_multimodal_sdk(file_path)

        return raw_text

    def parse_docx(self, file_path: str, file_size_mb: float) -> str:
        """Converts DOCX to Markdown format to natively preserve text hyperlinks."""
        if file_size_mb < 10.0:
            with open(file_path, "rb") as docx_file:
                result = mammoth.convert_to_markdown(docx_file)
                return result.value
        else:
            try:
                from docling.document_converter import DocumentConverter
                converter = DocumentConverter()
                result = converter.convert(file_path)
                return result.document.export_to_markdown()
            except ImportError:
                with open(file_path, "rb") as docx_file:
                    return mammoth.convert_to_markdown(docx_file).value

    @staticmethod
    def _parse_csv_with_stdlib(file_path: str) -> str:
        """Dependency-free CSV reading for slim deployments (e.g. Vercel)."""
        with open(file_path, newline="", encoding="utf-8-sig", errors="replace") as handle:
            return "\n".join("\t".join(row) for row in csv.reader(handle))

    def parse_csv(self, file_path: str, file_size_mb: float) -> str:
        """Uses Polars/Pandas when installed, with a stdlib fallback.

        These accelerators are part of the optional `full` extra so they are
        not bundled into the Vercel function (they alone add >200 MB).
        """
        if file_size_mb >= 100.0:
            try:
                import polars as pl

                return pl.read_csv(file_path).write_csv()
            except ImportError:
                logger.info("polars not installed — using stdlib CSV reader.")
                return self._parse_csv_with_stdlib(file_path)

        try:
            import pandas as pd

            return pd.read_csv(file_path).to_string()
        except ImportError:
            logger.info("pandas not installed — using stdlib CSV reader.")
            return self._parse_csv_with_stdlib(file_path)

    def parse_html(self, file_path: str) -> str:
        """Strips boilerplate noise while isolating and mapping text hyperlinks."""
        with open(file_path, 'rb') as f:
            raw_content = f.read()
        
        extracted_text = trafilatura.extract(raw_content, include_links=True)
        if extracted_text:
            return extracted_text
            
        normalized_html = self._normalize_text(raw_content)
        tree = HTMLParser(normalized_html)
        
        for a_tag in tree.css('a'):
            href = a_tag.attributes.get('href')
            anchor_text = a_tag.text(strip=True)
            if href and anchor_text:
                a_tag.replace_with(f" {anchor_text} ({href}) ")
                
        if tree.body:
            return tree.body.text(separator='\n', strip=True)
        return tree.text(separator='\n', strip=True)

    def parse_markdown(self, file_path: str) -> str:
        """Parses Markdown and extracts literal text blocks alongside active link nodes."""
        with open(file_path, 'rb') as f:
            content = self._normalize_text(f.read())
        
        ast_data = self.md_parser(content)
        
        def extract_ast_text(nodes):
            text_segments = []
            for node in nodes:
                if node.get('type') == 'link':
                    link_url = node.get('attrs', {}).get('url', '')
                    link_text = extract_ast_text(node.get('children', []))
                    text_segments.append(f"[{link_text}]({link_url})")
                else:
                    if 'text' in node:
                        text_segments.append(node['text'])
                    if 'children' in node:
                        text_segments.append(extract_ast_text(node['children']))
            return " ".join(text_segments)
            
        return extract_ast_text(ast_data)

    def parse_via_multimodal_sdk(self, file_path: str, custom_prompt: str = None) -> str:
        """Uploads files via File API to process images, scanned PDFs, or complex audio files."""
        default_prompt = (
            "Analyze this asset in rigorous, comprehensive detail. Extract and analyze all structural "
            "layouts, textual components, verbal transcripts, and contextual nuances within the resource file."
        )
        prompt = custom_prompt if custom_prompt else default_prompt
        
        if self.client is None:
            return ("[Gemini Multimodal Processing Pipeline Failure]: "
                    "GEMINI_API_KEY is not set.")

        uploaded_asset = None
        try:
            # Native asynchronous streaming chunk upload to Gemini infrastructure
            uploaded_asset = self.client.files.upload(file=file_path)
            
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[prompt, uploaded_asset]
            )
            return response.text.strip()
        except Exception as e:
            return f"[Gemini Multimodal Processing Pipeline Failure]: {str(e)}"
        finally:
            # Clean remote asset tracking footprint from the operational workspace instance
            if uploaded_asset is not None:
                try:
                    self.client.files.delete(name=uploaded_asset.name)
                except Exception:
                    pass

    def process_document(self, file_path: str, channel: str = 'chat', custom_prompt: str = None, on_page=None) -> str:
        """Main routing pipeline that catches images, audio, and fallback formats for LLM processing."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Target file not found: {file_path}")

        file_size_bytes = os.path.getsize(file_path)
        file_size_mb = file_size_bytes / (1024 * 1024)
        
        mime_type, _ = mimetypes.guess_type(file_path)
        ext = os.path.splitext(file_path)[1].lower()

        # ROUTE 1: Multimodal SDK for Images and Visual Assets
        if ext in ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff'] or (mime_type and mime_type.startswith('image/')):
            raw_output = self.parse_via_multimodal_sdk(file_path, custom_prompt=custom_prompt)
            
        # ROUTE 2: Multimodal SDK for Audio Assets (Songs, Voice clips, WAV/MP3 files)
        elif ext in ['.mp3', '.wav', '.m4a', '.ogg', '.flac'] or (mime_type and mime_type.startswith('audio/')):
            raw_output = self.parse_via_multimodal_sdk(file_path, custom_prompt=custom_prompt)

        # ROUTE 3: PDF Rule-Based Check (With Image-Only Scanner Fallback)
        elif ext == '.pdf' or mime_type == 'application/pdf':
            raw_output = self.parse_pdf(file_path, on_page=on_page)
            # If the PDF is scanned or image-heavy (returns little to no plaintext context)
            if len(raw_output.strip()) < 50:
                raw_output = self.parse_via_multimodal_sdk(file_path, custom_prompt=custom_prompt)
                
        # ROUTE 4: Traditional Document Core Engine Layout Parsers
        elif ext == '.docx' or mime_type == 'application/vnd.openxmlformats-officedocumentwordprocessingml.document':
            raw_output = self.parse_docx(file_path, file_size_mb)
        elif ext in ['.csv', '.tsv']:
            raw_output = self.parse_csv(file_path, file_size_mb)
        elif ext in ['.html', '.htm'] or mime_type == 'text/html':
            raw_output = self.parse_html(file_path)
        elif ext in ['.md', '.markdown']:
            raw_output = self.parse_markdown(file_path)
        else:
            with open(file_path, 'rb') as f:
                raw_output = self._normalize_text(f.read())

        final_text = ftfy.fix_text(raw_output).strip()

        if channel.lower() == 'voice':
            final_text = self._clean_for_voice(final_text)

        return final_text


class GlobalExtractionEngine:
    def __init__(self):
        self.email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        self.phone_pattern = r'(?:\+\d{1,3}[-\s]?)?\(?\d{3}\)?[-\s]?\d{3}[-\s]?\d{4,6}|\b03\d{9}\b'
        
        self.section_headers = {
            "education": r'\b(education|academic background|studies|qualification|university)\b',
            "experience": r'\b(experience|work history|employment|professional background|career)\b',
            "projects": r'\b(projects|technical projects|key projects|portfolio pieces)\b',
            "skills": r'\b(skills|technical skills|competencies|core proficiencies|languages)\b'
        }

    def extract_links(self, text: str) -> list:
        """Extracts all literal and markdown links parsed within the document."""
        md_links = re.findall(r'\[.*?\]\((https?://[^\s\)]+)\)', text)
        raw_links = re.findall(r'(https?://[^\s\)]+)', text)
        return list(dict.fromkeys(md_links + raw_links))

    def extract_contact_info(self, text: str) -> dict:
        """Globally isolates communication markers and headers context elements."""
        emails = re.findall(self.email_pattern, text)
        phones = re.findall(self.phone_pattern, text)
        
        location = None
        lines = text.split('\n')
        for line in lines[:20]:
            if '📍' in line or any(k in line.lower() for k in ['location:', 'address:', 'residence:']):
                location = re.sub(r'(location:|address:|residence:|📍)', '', line, flags=re.IGNORECASE).strip()
                break
            elif re.search(r'^[A-Z][a-zA-Z\s]+,\s[A-Z][a-zA-Z\s]+$', line.strip()):
                location = line.strip()
                break

        return {
            "emails": list(dict.fromkeys(emails)),
            "phones": list(dict.fromkeys(phones)),
            "location": location
        }

    def extract_section(self, text: str, target_section: str) -> str:
        """Dynamically chunks and slices targeted document components using regex headers."""
        target = target_section.lower()
        if target not in self.section_headers:
            return f"Section '{target_section}' is not a recognized profile component."

        lines = text.split('\n')
        content_blocks = []
        inside_target = False

        for line in lines:
            clean_line = line.strip()
            if not clean_line:
                if inside_target:
                    content_blocks.append(line)
                continue

            is_any_header = any(re.search(pattern, clean_line, re.IGNORECASE) for pattern in self.section_headers.values())
            is_target_header = re.search(self.section_headers[target], clean_line, re.IGNORECASE)

            if is_target_header:
                inside_target = True
                content_blocks.append(line)
                continue
            elif is_any_header and inside_target:
                break

            if inside_target:
                content_blocks.append(line)

        return "\n".join(content_blocks).strip()


class PortfolioAgentRouter:
    def __init__(self):
        self.layer = DataTransferLayer()
        self.engine = GlobalExtractionEngine()

    def route_query(self, file_path: str, user_query: str, channel: str = 'chat', on_page=None) -> dict:
        """Processes source assets or document targets, feeding downstream text descriptions to extraction intent channels."""
        document_text = self.layer.process_document(
            file_path, channel=channel, custom_prompt=user_query, on_page=on_page
        )
        query = user_query.lower()

        if any(k in query for k in ["link", "url", "github", "linkedin", "portfolio", "website"]):
            extracted = self.engine.extract_links(document_text)
            return {"intent": "links", "data": extracted}

        elif any(k in query for k in ["contact", "phone", "email", "call", "address", "location", "reach"]):
            extracted = self.engine.extract_contact_info(document_text)
            return {"intent": "contact", "data": extracted}

        for section in self.engine.section_headers.keys():
            if section in query:
                extracted = self.engine.extract_section(document_text, section)
                return {"intent": f"section_{section}", "data": extracted}

        return {"intent": "detailed_analysis", "data": document_text}


if __name__ == "__main__":
    agent = PortfolioAgentRouter()
    test_image = "ImageName.jpg"
    
    if os.path.exists(test_image):
        print(f"Analyzing local image target: {test_image}...\n")
        baseline_analysis = agent.route_query(test_image, "Tell me what is in the image in detail")
        print("--- AGENT ANALYSIS RESPONSE ---")
        print(baseline_analysis["data"])
    else:
        print(f"File '{test_image}' was not found in the root execution environment path.")