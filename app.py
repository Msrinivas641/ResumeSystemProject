from flask import Flask, request, jsonify, send_from_directory
import logging
import re
from typing import Dict, List, Set, Tuple
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SkillSyncAnalyzer:
    """
    A professional component for analyzing the gap between a resume and a job description.
    """
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name
        self.nlp = self._load_spacy_model()
        self.skills_taxonomy = self._load_skills_taxonomy()
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=1000,
            ngram_range=(1, 2)
        )
        logger.info("SkillSyncAnalyzer initialized successfully")

    def _load_spacy_model(self):
        try:
            nlp = spacy.load(self.model_name)
            logger.info(f"Successfully loaded spaCy model: {self.model_name}")
            return nlp
        except OSError as e:
            logger.error(f"Failed to load spaCy model {self.model_name}: {e}")
            # Use basic keyword matching if spaCy fails
            logger.info("Using fallback keyword matching instead of spaCy")
            return None

    def _load_skills_taxonomy(self) -> Set[str]:
        skills_taxonomy = {
            # Programming Languages
            "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
            "php", "swift", "kotlin", "r", "scala", "ruby",
            
            # Web Technologies
            "react", "angular", "vue", "node", "django", "flask", "spring", "express",
            "html", "css", "bootstrap", "jquery", "sass", "less",
            
            # Cloud & DevOps
            "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "git", "github",
            "gitlab", "terraform", "ansible", "puppet", "chef",
            
            # Databases
            "sql", "mysql", "postgresql", "mongodb", "redis", "oracle", "cassandra",
            "dynamodb", "sqlite", "nosql",
            
            # Data Science & AI
            "machine learning", "data science", "artificial intelligence", "deep learning",
            "tensorflow", "pytorch", "keras", "pandas", "numpy", "tableau", "power bi",
            "data analysis", "statistics", "nlp", "computer vision",
            
            # Methodologies & Practices
            "agile", "scrum", "kanban", "waterfall", "devops", "ci/cd", "tdd",
            "test driven development", "bdd",
            
            # Business & Soft Skills
            "project management", "leadership", "communication", "problem solving",
            "teamwork", "analytical skills", "strategic planning", "stakeholder management",
            "time management", "critical thinking",
            
            # Specific Tools & Platforms
            "jira", "confluence", "slack", "teams", "excel", "word", "powerpoint",
            "linux", "unix", "windows", "macos"
        }
        return skills_taxonomy

    def analyze_gap(self, resume_text: str, job_description_text: str) -> Dict:
        if not resume_text or not job_description_text:
            raise ValueError("Resume and job description texts cannot be empty")
        
        logger.info("Starting skill gap analysis")
        
        try:
            # Extract skills using appropriate method
            if self.nlp:
                jd_skills = self._extract_skills_with_spacy(job_description_text)
                user_skills = self._extract_skills_with_spacy(resume_text)
            else:
                jd_skills = self._extract_skills_fallback(job_description_text)
                user_skills = self._extract_skills_fallback(resume_text)

            # Calculate Matches and Gaps
            missing_skills, matching_skills = self._calculate_skill_gaps(jd_skills, user_skills)

            # Calculate Similarity Scores
            similarity_scores = self._calculate_comprehensive_similarity(resume_text, job_description_text)

            # Generate Suggestions
            suggestions = self._generate_suggestions(missing_skills, matching_skills, similarity_scores)

            # Generate Improvement Plan
            improvement_plan = self._generate_improvement_plan(missing_skills)

            # Compile Report
            report = self._compile_report(
                similarity_scores,
                matching_skills,
                missing_skills,
                suggestions,
                improvement_plan,
                len(jd_skills),
                len(user_skills)
            )
            
            logger.info("Skill gap analysis completed successfully")
            return report

        except Exception as e:
            logger.error(f"Error during skill gap analysis: {e}")
            return self._generate_error_report(str(e))

    def _extract_skills_fallback(self, text: str) -> List[str]:
        """Fallback skill extraction using simple keyword matching"""
        text_lower = text.lower()
        found_skills = set()
        
        for skill in self.skills_taxonomy:
            if skill in text_lower:
                found_skills.add(skill)
        
        return sorted(list(found_skills))

    def _extract_skills_with_spacy(self, text: str) -> List[str]:
        """Extract skills using spaCy NLP"""
        found_skills = set()
        doc = self.nlp(text.lower())
        
        for chunk in doc.noun_chunks:
            chunk_text = chunk.text.lower().strip()
            for skill in self.skills_taxonomy:
                if skill in chunk_text and len(skill) > 2:
                    found_skills.add(skill)
        
        for token in doc:
            if (token.text in self.skills_taxonomy and 
                token.is_alpha and 
                len(token.text) > 2):
                found_skills.add(token.text)
        
        return sorted(list(found_skills))

    def _calculate_skill_gaps(self, jd_skills: List[str], user_skills: List[str]) -> Tuple[List[str], List[str]]:
        jd_skills_set = set(jd_skills)
        user_skills_set = set(user_skills)
        
        missing_skills = sorted(list(jd_skills_set - user_skills_set))
        matching_skills = sorted(list(jd_skills_set & user_skills_set))
        
        return missing_skills, matching_skills

    def _calculate_comprehensive_similarity(self, text1: str, text2: str) -> Dict[str, float]:
        try:
            # Simple text preprocessing
            text1_clean = re.sub(r'[^a-zA-Z\s]', ' ', text1.lower())
            text2_clean = re.sub(r'[^a-zA-Z\s]', ' ', text2.lower())
            
            # TF-IDF Cosine Similarity
            tfidf_matrix = self.vectorizer.fit_transform([text1_clean, text2_clean])
            cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
            tfidf_score = float(cosine_sim[0][0])
            
            # Jaccard Similarity
            words1 = set(text1_clean.split())
            words2 = set(text2_clean.split())
            intersection = words1.intersection(words2)
            union = words1.union(words2)
            jaccard_score = len(intersection) / len(union) if union else 0.0
            
            return {
                "tfidf_cosine": tfidf_score,
                "jaccard": jaccard_score,
                "overall": (tfidf_score * 0.7 + jaccard_score * 0.3)
            }
            
        except Exception as e:
            logger.warning(f"Similarity calculation issue: {e}")
            return {"tfidf_cosine": 0.0, "jaccard": 0.0, "overall": 0.0}

    def _generate_suggestions(self, missing_skills: List[str], 
                            matching_skills: List[str], 
                            similarity_scores: Dict[str, float]) -> List[str]:
        suggestions = []
        overall_score = similarity_scores["overall"]
        
        if missing_skills:
            top_missing = missing_skills[:5]
            suggestions.append(f"Add these high-priority keywords to your resume: {', '.join(top_missing)}")
        
        if overall_score < 0.4:
            suggestions.append("Your resume has low alignment with the job description. Consider restructuring your experience.")
        elif overall_score < 0.7:
            suggestions.append("Rephrase your bullet points to better mirror the job description language.")
        else:
            suggestions.append("Strong alignment detected! Focus on highlighting your most relevant achievements.")
        
        if matching_skills:
            suggestions.append(f"Highlight these matched skills: {', '.join(matching_skills[:3])}")
        
        if not suggestions:
            suggestions.append("Review both documents to better align your experience.")
        
        return suggestions

    def _generate_improvement_plan(self, missing_skills: List[str]) -> List[Dict]:
        improvement_plan = []
        high_priority_skills = missing_skills[:3]
        medium_priority_skills = missing_skills[3:6]
        
        for skill in high_priority_skills:
            improvement_plan.append({
                "skill": skill,
                "priority": "high",
                "action": f"Add '{skill}' to your skills section",
                "impact": "Critical for automated screening"
            })
        
        for skill in medium_priority_skills:
            improvement_plan.append({
                "skill": skill,
                "priority": "medium",
                "action": f"Mention '{skill}' in projects section",
                "impact": "Shows learning ability"
            })
        
        return improvement_plan

    def _compile_report(self, similarity_scores: Dict, matching_skills: List[str],
                       missing_skills: List[str], suggestions: List[str],
                       improvement_plan: List[Dict], jd_skill_count: int,
                       user_skill_count: int) -> Dict:
        overall_score = similarity_scores["overall"]
        
        return {
            "summary": {
                "overall_match_score": round(overall_score * 100, 1),
                "skill_match_ratio": f"{len(matching_skills)}/{jd_skill_count}",
                "match_percentage": round(len(matching_skills) / jd_skill_count * 100, 1) if jd_skill_count > 0 else 0,
                "interpretation": self._interpret_score(overall_score)
            },
            "detailed_metrics": {
                "tfidf_cosine_similarity": round(similarity_scores["tfidf_cosine"] * 100, 1),
                "jaccard_similarity": round(similarity_scores["jaccard"] * 100, 1),
                "skills_identified": {
                    "job_description": jd_skill_count,
                    "resume": user_skill_count
                }
            },
            "skill_analysis": {
                "matching_skills": matching_skills,
                "missing_skills": missing_skills
            },
            "recommendations": {
                "suggestions": suggestions,
                "improvement_plan": improvement_plan
            }
        }

    def _generate_error_report(self, error_message: str) -> Dict:
        return {
            "summary": {
                "overall_match_score": 0,
                "skill_match_ratio": "0/0",
                "match_percentage": 0,
                "interpretation": f"Analysis failed: {error_message}"
            },
            "detailed_metrics": {
                "tfidf_cosine_similarity": 0,
                "jaccard_similarity": 0,
                "skills_identified": {"job_description": 0, "resume": 0}
            },
            "skill_analysis": {
                "matching_skills": [],
                "missing_skills": []
            },
            "recommendations": {
                "suggestions": ["Please check your input and try again."],
                "improvement_plan": []
            }
        }

    def _interpret_score(self, score: float) -> str:
        if score >= 0.8:
            return "Excellent match"
        elif score >= 0.6:
            return "Good match"
        elif score >= 0.4:
            return "Moderate match"
        else:
            return "Low match"

# Initialize analyzer
analyzer = SkillSyncAnalyzer()

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

@app.route('/')
def serve_frontend():
    return send_from_directory('.', 'test_frontend.html')

@app.route('/test_frontend.html')
def serve_test_frontend():
    return send_from_directory('.', 'test_frontend.html')

@app.route('/api/analyze', methods=['POST', 'OPTIONS'])
def analyze_resume():
    if request.method == 'OPTIONS':
        return '', 200
        
    try:
        data = request.get_json()
        resume_text = data.get('resume_text', '')
        job_description = data.get('job_description', '')
        
        if not resume_text or not job_description:
            return jsonify({'error': 'Both resume and job description are required'}), 400
        
        analysis_result = analyzer.analyze_gap(resume_text, job_description)
        return jsonify(analysis_result)
        
    except Exception as e:
        logger.error(f"Error in analysis: {e}")
        return jsonify({'error': 'Analysis failed'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'service': 'SkillSync Analyzer'})

if __name__ == '__main__':
    print(" Starting SkillSync Analyzer Server...")
    print("Server available at: http://localhost:5000")
    print("API endpoint: http://localhost:5000/api/analyze")
    print(" Frontend: http://localhost:5000")
    app.run(debug=True, port=5000, host='0.0.0.0')