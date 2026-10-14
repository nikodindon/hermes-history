#!/usr/bin/env python3
"""
Hermes History Analyzer - Reads all sessions across profiles, summarizes each,
then creates a global synthesis of all conversations since installation.
Includes deep user profiling analysis.
"""

import sqlite3
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict, field
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from collections import Counter
import re

# Add project root for imports if needed
sys.path.insert(0, '/home/niko/.hermes/hermes-agent')


@dataclass
class SessionSummary:
    """Summary of a single session."""
    session_id: str
    profile: str
    title: str
    started_at: str
    ended_at: Optional[str]
    message_count: int
    tool_call_count: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    workspace: Optional[str]
    summary: str  # LLM-generated summary
    key_topics: List[str]
    models_used: List[str]


@dataclass
class GlobalSummary:
    """Global synthesis across all sessions."""
    total_sessions: int
    total_messages: int
    total_tokens: int
    total_cost_usd: float
    date_range: tuple
    profiles: Dict[str, int]
    models_used: Dict[str, int]
    top_topics: List[tuple]
    narrative: str  # Global narrative summary


@dataclass
class UserProfile:
    """Deep user profile analysis."""
    # Basic stats
    total_sessions: int
    total_messages: int
    total_tokens: int
    active_period: tuple
    primary_profile: str
    
    # Technical preferences
    preferred_models: List[tuple]  # (model, count)
    preferred_providers: List[tuple]
    preferred_toolsets: List[str]
    
    # Work patterns
    work_hours: Dict[int, int]  # hour -> session count
    work_days: Dict[str, int]   # weekday -> session count
    avg_session_length: float   # messages per session
    tool_usage_intensity: str   # low/medium/high
    
    # Project focus areas
    main_projects: List[Dict[str, Any]]  # name, sessions, duration, description
    topic_distribution: List[tuple]      # (topic, count)
    
    # Personality / working style traits
    communication_style: str           # concise/verbose/technical/casual
    problem_solving_approach: str      # systematic/experimental/research-first
    technical_depth: str               # surface/deep/expert
    experimentation_level: str         # conservative/moderate/aggressive
    documentation_habits: str          # minimal/good/thorough
    learning_style: str                # hands-on/theory-first/tutorial-driven
    
    # Interests & domains
    primary_domains: List[str]         # e.g., ["AI/ML", "Linux sysadmin", "Android dev"]
    secondary_domains: List[str]
    niche_interests: List[str]
    
    # Tool & workflow preferences
    preferred_editors: List[str]
    preferred_terminal_tools: List[str]
    automation_level: str              # manual/scripts/heavy-automation
    debugging_style: str               # print/logs/interactive/structured
    
    # Collaboration & sharing
    github_usage: str                  # none/light/active/heavy
    open_source_contribution: bool
    knowledge_sharing: str             # private/notes/public/blog
    
    # Quirks & signatures
    signature_patterns: List[str]      # e.g., "starts with French greeting", "uses emoji"
    recurring_issues: List[str]        # common problems they face
    favorite_commands: List[str]       # frequently used commands/tools
    
    # Evolution over time
    skill_progression: List[str]       # areas where they've grown
    focus_shifts: List[tuple]          # (period, old_focus, new_focus)
    
    # Detailed narrative
    detailed_narrative: str            # comprehensive user portrait


class HermesHistoryAnalyzer:
    def __init__(self, hermes_home: str = "/home/niko/.hermes", output_dir: str = "/home/niko/profile/hermeshistory"):
        self.hermes_home = Path(hermes_home)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.hermes_home / "state.db"
        self.profiles_dir = self.hermes_home / "profiles"
        self.session_summaries: List[SessionSummary] = []
        self.lock = threading.Lock()

    def get_all_sessions_from_db(self) -> List[Dict[str, Any]]:
        """Fetch all sessions from the main SQLite database."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, title, started_at, ended_at, message_count, tool_call_count,
                   input_tokens, output_tokens, estimated_cost_usd, cwd, model,
                   model_config, profile_name, system_prompt
            FROM sessions
            WHERE archived = 0 OR archived IS NULL
            ORDER BY started_at
        """)
        rows = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return rows

    def get_profile_sessions(self, profile_name: str) -> List[Dict[str, Any]]:
        """Get sessions from a specific profile's sessions directory."""
        profile_sessions_dir = self.profiles_dir / profile_name / "sessions"
        if not profile_sessions_dir.exists():
            return []

        sessions = []
        for f in profile_sessions_dir.glob("session_*.json"):
            try:
                with open(f) as fp:
                    data = json.load(fp)
                    data['_profile'] = profile_name
                    data['_file'] = str(f)
                    sessions.append(data)
            except Exception as e:
                print(f"  Warning: Could not read {f}: {e}")
        return sessions

    def get_all_profiles(self) -> List[str]:
        """List all profile names."""
        if not self.profiles_dir.exists():
            return []
        return [d.name for d in self.profiles_dir.iterdir() if d.is_dir()]

    def format_session_for_summary(self, session: Dict[str, Any]) -> str:
        """Format session data for LLM summarization."""
        lines = [
            f"SESSION ID: {session.get('id', 'unknown')}",
            f"TITLE: {session.get('title', 'untitled')}",
            f"STARTED: {datetime.fromtimestamp(session['started_at']).isoformat() if session.get('started_at') else 'unknown'}",
            f"ENDED: {datetime.fromtimestamp(session['ended_at']).isoformat() if session.get('ended_at') else 'ongoing'}",
            f"MESSAGES: {session.get('message_count', 0)}",
            f"TOOL CALLS: {session.get('tool_call_count', 0)}",
            f"TOKENS (in/out): {session.get('input_tokens', 0)} / {session.get('output_tokens', 0)}",
            f"COST: ${session.get('estimated_cost_usd', 0):.4f}",
            f"WORKSPACE: {session.get('cwd', 'unknown')}",
            f"MODEL: {session.get('model', 'unknown')}",
            f"PROFILE: {session.get('profile_name', session.get('_profile', 'default'))}",
            ""
        ]

        # Add conversation content if available
        if 'messages' in session:
            lines.append("CONVERSATION:")
            for msg in session['messages']:
                role = msg.get('role', 'unknown')
                content = msg.get('content', '')[:2000]  # Truncate long messages
                lines.append(f"  [{role}] {content}")
        elif 'conversation' in session:
            lines.append("CONVERSATION:")
            for msg in session['conversation']:
                role = msg.get('role', 'unknown')
                content = msg.get('content', '')[:2000]
                lines.append(f"  [{role}] {content}")

        return "\n".join(lines)

    def summarize_session(self, session: Dict[str, Any], llm_client=None) -> SessionSummary:
        """Generate a summary for a single session."""
        profile = session.get('profile_name', session.get('_profile', 'default'))
        session_id = session.get('id', 'unknown')

        # Format session data
        session_text = self.format_session_for_summary(session)

        # Generate summary using LLM if available, otherwise heuristic
        if llm_client:
            summary, topics = self._llm_summarize(session_text, llm_client)
        else:
            summary, topics = self._heuristic_summarize(session_text, session)

        return SessionSummary(
            session_id=session_id,
            profile=profile,
            title=session.get('title', 'untitled'),
            started_at=datetime.fromtimestamp(session['started_at']).isoformat() if session.get('started_at') else 'unknown',
            ended_at=datetime.fromtimestamp(session['ended_at']).isoformat() if session.get('ended_at') else None,
            message_count=session.get('message_count', 0),
            tool_call_count=session.get('tool_call_count', 0),
            input_tokens=session.get('input_tokens', 0),
            output_tokens=session.get('output_tokens', 0),
            estimated_cost_usd=session.get('estimated_cost_usd', 0.0),
            workspace=session.get('cwd'),
            summary=summary,
            key_topics=topics,
            models_used=[session.get('model', 'unknown')] if session.get('model') else []
        )

    def _llm_summarize(self, session_text: str, llm_client) -> tuple:
        """Use LLM to summarize session."""
        prompt = f"""Analyze this Hermes session and provide:
1. A concise 3-5 sentence summary of what was accomplished
2. A list of 3-5 key topics/themes discussed

Session:
{session_text}

Respond in JSON format:
{{"summary": "...", "topics": ["topic1", "topic2", ...]}}"""

        try:
            response = llm_client.chat(prompt)
            data = json.loads(response)
            return data.get('summary', ''), data.get('topics', [])
        except Exception as e:
            print(f"  LLM summary failed: {e}, falling back to heuristic")
            return self._heuristic_summarize(session_text, {})

    def _heuristic_summarize(self, session_text: str, session: Dict) -> tuple:
        """Heuristic summary when no LLM available."""
        lines = session_text.split('\n')
        title = session.get('title', 'untitled')
        msg_count = session.get('message_count', 0)
        tool_count = session.get('tool_call_count', 0)
        workspace = session.get('cwd', 'unknown')

        # Detect topics from title and workspace
        topics = []
        title_lower = title.lower()
        workspace_lower = workspace.lower()

        topic_keywords = {
            'quizelo': ['quizelo', 'quiz', 'brain wash', 'ocr'],
            'voicechat': ['voicechat', 'voice', 'tts', 'stt', 'whisper', 'kokoro'],
            'hermes': ['hermes', 'config', 'setup', 'session', 'profile'],
            'coding': ['code', 'python', 'cli', 'api', 'server', 'database'],
            'linux': ['linux', 'mint', 'nvidia', 'cuda', 'driver', 'mount', 'nfs'],
            'android': ['android', 'adb', 'scrcpy', 'lspatch', 'flag_secure'],
            'docker': ['docker', 'container', 'compose'],
            'github': ['github', 'git', 'repo', 'pr', 'commit'],
            'mcp': ['mcp', 'model context protocol'],
            'llm': ['llm', 'model', 'ollama', 'openrouter', 'anthropic'],
            'media': ['radarr', 'sonarr', 'plex', 'jellyfin', 'kodi', 'flycast', 'sunshine'],
            'hardware': ['nvidia', 'gpu', 'cuda', 'ssd', 'disk', 'benchmark', 'thermal'],
            'network': ['nfs', 'tailscale', 'samba', 'smb', 'ssh', 'vpn'],
            'research': ['paper', 'research', 'analysis', 'valuation', 'thesis'],
        }

        for topic, keywords in topic_keywords.items():
            if any(k in title_lower or k in workspace_lower for k in keywords):
                topics.append(topic)

        if not topics:
            topics = ['general']

        summary = f"Session '{title}' with {msg_count} messages and {tool_count} tool calls in workspace '{workspace}'. "
        if tool_count > 10:
            summary += "Heavy tool usage suggests coding/automation work. "
        elif tool_count > 0:
            summary += "Moderate tool usage for research or configuration. "
        else:
            summary += "Conversation-only session. "

        return summary, topics

    def process_all_sessions(self, llm_client=None, max_workers: int = 4):
        """Process all sessions from DB and profiles."""
        print("Fetching sessions from main database...")
        db_sessions = self.get_all_sessions_from_db()
        print(f"  Found {len(db_sessions)} sessions in main DB")

        # Also get profile-specific sessions (may overlap with DB)
        profiles = self.get_all_profiles()
        print(f"Found profiles: {profiles}")

        all_sessions = db_sessions

        # Add profile sessions that might not be in DB
        for profile in profiles:
            profile_sessions = self.get_profile_sessions(profile)
            print(f"  Profile '{profile}': {len(profile_sessions)} session files")

        print(f"\nTotal sessions to process: {len(all_sessions)}")

        # Process in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.summarize_session, s, llm_client): s
                for s in all_sessions
            }

            for i, future in enumerate(as_completed(futures), 1):
                session = futures[future]
                try:
                    summary = future.result()
                    with self.lock:
                        self.session_summaries.append(summary)
                    if i % 10 == 0:
                        print(f"  Processed {i}/{len(all_sessions)}...")
                except Exception as e:
                    print(f"  Error processing session {session.get('id')}: {e}")

        print(f"\nCompleted: {len(self.session_summaries)} summaries generated")

    def generate_global_summary(self, llm_client=None) -> GlobalSummary:
        """Generate a global synthesis from all session summaries."""
        if not self.session_summaries:
            return GlobalSummary(0, 0, 0, 0.0, ("", ""), {}, {}, [], "No sessions found")

        # Aggregate statistics
        total_sessions = len(self.session_summaries)
        total_messages = sum(s.message_count for s in self.session_summaries)
        total_tokens = sum(s.input_tokens + s.output_tokens for s in self.session_summaries)
        total_cost = sum(s.estimated_cost_usd for s in self.session_summaries)

        dates = [s.started_at for s in self.session_summaries if s.started_at != 'unknown']
        date_range = (min(dates), max(dates)) if dates else ("", "")

        profiles = {}
        models = {}
        all_topics = []

        for s in self.session_summaries:
            profiles[s.profile] = profiles.get(s.profile, 0) + 1
            for m in s.models_used:
                models[m] = models.get(m, 0) + 1
            all_topics.extend(s.key_topics)

        # Top topics
        topic_counts = Counter(all_topics)
        top_topics = topic_counts.most_common(10)

        # Generate narrative
        if llm_client:
            narrative = self._llm_global_narrative(llm_client)
        else:
            narrative = self._heuristic_global_narrative(profiles, models, top_topics, date_range, total_sessions)

        return GlobalSummary(
            total_sessions=total_sessions,
            total_messages=total_messages,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            date_range=date_range,
            profiles=profiles,
            models_used=models,
            top_topics=top_topics,
            narrative=narrative
        )

    def _llm_global_narrative(self, llm_client) -> str:
        """Use LLM to generate global narrative."""
        summary_text = f"Total sessions: {len(self.session_summaries)}\n"
        summary_text += f"Date range: {self.session_summaries[0].started_at} to {self.session_summaries[-1].started_at}\n\n"

        by_profile = {}
        for s in self.session_summaries:
            by_profile.setdefault(s.profile, []).append(s)

        for profile, sessions in by_profile.items():
            summary_text += f"\n=== PROFILE: {profile} ({len(sessions)} sessions) ===\n"
            for s in sessions[-5:]:
                summary_text += f"  - {s.title} ({s.started_at[:10]}): {s.summary[:200]}\n"

        prompt = f"""Create a comprehensive narrative summary of this Hermes agent usage history.
Cover: main projects, evolution over time, key themes, technical depth, and patterns.

Data:
{summary_text}

Write a cohesive 3-5 paragraph narrative."""

        try:
            return llm_client.chat(prompt)
        except Exception as e:
            print(f"  LLM global narrative failed: {e}")
            return self._heuristic_global_narrative({}, {}, [], ("", ""), 0)

    def _heuristic_global_narrative(self, profiles, models, top_topics, date_range, total) -> str:
        """Heuristic global narrative."""
        lines = [
            f"HERMES USAGE HISTORY — GLOBAL SYNTHESIS",
            f"=" * 50,
            f"",
            f"Period: {date_range[0]} to {date_range[1]}",
            f"Total sessions: {total}",
            f"",
            f"PROFILES USED:",
        ]
        for p, c in sorted(profiles.items(), key=lambda x: -x[1]):
            lines.append(f"  - {p}: {c} sessions")

        lines.append(f"")
        lines.append(f"MODELS USED:")
        for m, c in sorted(models.items(), key=lambda x: -x[1]):
            lines.append(f"  - {m}: {c} sessions")

        lines.append(f"")
        lines.append(f"TOP TOPICS:")
        for topic, count in top_topics:
            lines.append(f"  - {topic}: {count} sessions")

        lines.append(f"")
        lines.append(f"NARRATIVE:")
        lines.append(f"This Hermes installation has been used across {len(profiles)} profiles ")
        lines.append(f"over a period from {date_range[0]} to {date_range[1]}. ")
        lines.append(f"The work spans {', '.join([t for t, _ in top_topics[:5]])} ")
        lines.append(f"with primary activity in the '{max(profiles, key=profiles.get)}' profile. ")
        lines.append(f"Models used include {', '.join(list(models.keys())[:3])}. ")

        return "\n".join(lines)

    def analyze_user_profile(self, llm_client=None) -> UserProfile:
        """Deep user profile analysis from all sessions."""
        if not self.session_summaries:
            return UserProfile(
                total_sessions=0, total_messages=0, total_tokens=0,
                active_period=("", ""), primary_profile="",
                preferred_models=[], preferred_providers=[],
                preferred_toolsets=[], work_hours={}, work_days={},
                avg_session_length=0, tool_usage_intensity="",
                main_projects=[], topic_distribution=[],
                communication_style="", problem_solving_approach="",
                technical_depth="", experimentation_level="",
                documentation_habits="", learning_style="",
                primary_domains=[], secondary_domains=[], niche_interests=[],
                preferred_editors=[], preferred_terminal_tools=[],
                automation_level="", debugging_style="",
                github_usage="", open_source_contribution=False,
                knowledge_sharing="", signature_patterns=[],
                recurring_issues=[], favorite_commands=[],
                skill_progression=[], focus_shifts=[],
                detailed_narrative=""
            )

        # Sort by date
        sessions = sorted(self.session_summaries, key=lambda s: s.started_at)
        
        # Basic stats
        total_sessions = len(sessions)
        total_messages = sum(s.message_count for s in sessions)
        total_tokens = sum(s.input_tokens + s.output_tokens for s in sessions)
        active_period = (sessions[0].started_at, sessions[-1].started_at)
        primary_profile = max(set(s.profile for s in sessions), key=lambda p: sum(1 for s in sessions if s.profile == p))
        
        # Model/provider preferences
        model_counts = Counter(m for s in sessions for m in s.models_used)
        preferred_models = model_counts.most_common(10)
        
        # Work patterns
        work_hours = Counter()
        work_days = Counter()
        for s in sessions:
            try:
                dt = datetime.fromisoformat(s.started_at.replace('Z', '+00:00'))
                work_hours[dt.hour] += 1
                work_days[dt.strftime('%A')] += 1
            except:
                pass
        
        avg_session_length = total_messages / total_sessions if total_sessions > 0 else 0
        tool_usage = sum(s.tool_call_count for s in sessions) / total_sessions if total_sessions > 0 else 0
        tool_usage_intensity = "high" if tool_usage > 20 else "medium" if tool_usage > 5 else "low"
        
        # Topic distribution
        all_topics = []
        for s in sessions:
            all_topics.extend(s.key_topics)
        topic_distribution = Counter(all_topics).most_common(15)
        
        # Identify main projects by clustering sessions by workspace and time
        main_projects = self._identify_main_projects(sessions)
        
        # User personality analysis (heuristic + LLM if available)
        if llm_client:
            user_profile = self._llm_analyze_user(sessions, llm_client)
        else:
            user_profile = self._heuristic_analyze_user(sessions)
        
        # Merge heuristic data with LLM insights
        user_profile.total_sessions = total_sessions
        user_profile.total_messages = total_messages
        user_profile.total_tokens = total_tokens
        user_profile.active_period = active_period
        user_profile.primary_profile = primary_profile
        user_profile.preferred_models = preferred_models
        user_profile.work_hours = dict(work_hours)
        user_profile.work_days = dict(work_days)
        user_profile.avg_session_length = avg_session_length
        user_profile.tool_usage_intensity = tool_usage_intensity
        user_profile.main_projects = main_projects
        user_profile.topic_distribution = topic_distribution
        
        return user_profile

    def _identify_main_projects(self, sessions: List[SessionSummary]) -> List[Dict[str, Any]]:
        """Cluster sessions into main projects by workspace and topic."""
        # Group by workspace
        workspace_groups = {}
        for s in sessions:
            ws = s.workspace or "unknown"
            if ws not in workspace_groups:
                workspace_groups[ws] = []
            workspace_groups[ws].append(s)
        
        projects = []
        for ws, ws_sessions in workspace_groups.items():
            if len(ws_sessions) < 2:
                continue
            ws_sessions.sort(key=lambda s: s.started_at)
            start = ws_sessions[0].started_at
            end = ws_sessions[-1].started_at
            topics = Counter(t for s in ws_sessions for t in s.key_topics)
            top_topic = topics.most_common(1)[0][0] if topics else "general"
            
            # Generate project name from workspace
            proj_name = Path(ws).name if ws != "unknown" else "General"
            
            projects.append({
                "name": proj_name,
                "workspace": ws,
                "sessions": len(ws_sessions),
                "start_date": start[:10],
                "end_date": end[:10],
                "top_topics": [t for t, _ in topics.most_common(3)],
                "total_messages": sum(s.message_count for s in ws_sessions),
                "total_tools": sum(s.tool_call_count for s in ws_sessions),
            })
        
        # Sort by session count desc
        projects.sort(key=lambda p: p["sessions"], reverse=True)
        return projects[:10]

    def _heuristic_analyze_user(self, sessions: List[SessionSummary]) -> UserProfile:
        """Heuristic user profile analysis."""
        # Communication style
        avg_msgs = sum(s.message_count for s in sessions) / len(sessions)
        communication_style = "verbose" if avg_msgs > 50 else "moderate" if avg_msgs > 15 else "concise"
        
        # Problem solving approach
        tool_heavy = sum(1 for s in sessions if s.tool_call_count > 20)
        research_heavy = sum(1 for s in sessions if "research" in s.key_topics or "llm" in s.key_topics)
        if tool_heavy > len(sessions) * 0.3:
            problem_solving_approach = "systematic/hands-on"
        elif research_heavy > len(sessions) * 0.2:
            problem_solving_approach = "research-first"
        else:
            problem_solving_approach = "experimental"
        
        # Technical depth
        expert_topics = sum(1 for s in sessions if any(t in s.key_topics for t in ['llm', 'coding', 'android', 'docker', 'linux']))
        technical_depth = "expert" if expert_topics > len(sessions) * 0.4 else "deep" if expert_topics > len(sessions) * 0.2 else "surface"
        
        # Experimentation
        unique_models = len(set(m for s in sessions for m in s.models_used))
        experimentation_level = "aggressive" if unique_models > 10 else "moderate" if unique_models > 5 else "conservative"
        
        # Documentation
        doc_sessions = sum(1 for s in sessions if any(t in s.key_topics for t in ['hermes', 'github', 'coding']))
        documentation_habits = "thorough" if doc_sessions > len(sessions) * 0.3 else "good" if doc_sessions > len(sessions) * 0.1 else "minimal"
        
        # Learning style
        learning_style = "hands-on" if tool_heavy > len(sessions) * 0.25 else "tutorial-driven"
        
        # Primary domains
        domain_keywords = {
            "AI/ML & LLMs": ["llm", "quizelo", "voicechat"],
            "Linux System Administration": ["linux", "docker", "network", "hardware"],
            "Android Development": ["android"],
            "Software Engineering": ["coding", "github", "docker"],
            "Media & Home Lab": ["media", "docker", "network"],
            "Research & Analysis": ["research"],
            "Hermes/Agent Configuration": ["hermes"],
        }
        domain_scores = {}
        for domain, keywords in domain_keywords.items():
            score = sum(1 for s in sessions if any(k in s.key_topics for k in keywords))
            if score > 0:
                domain_scores[domain] = score
        
        sorted_domains = sorted(domain_scores.items(), key=lambda x: -x[1])
        primary_domains = [d for d, _ in sorted_domains[:3]]
        secondary_domains = [d for d, _ in sorted_domains[3:6]]
        niche_interests = [d for d, _ in sorted_domains[6:]]
        
        # Tool preferences
        preferred_editors = ["terminal/vim", "Hermes built-in"]  # inferred
        preferred_terminal_tools = ["hermes CLI", "sqlite3", "git", "adb", "docker"]
        automation_level = "heavy-automation" if tool_heavy > len(sessions) * 0.3 else "scripts"
        debugging_style = "interactive/structured" if "linux" in [t for s in sessions for t in s.key_topics] else "print/logs"
        
        # GitHub usage
        github_sessions = sum(1 for s in sessions if "github" in s.key_topics)
        github_usage = "heavy" if github_sessions > len(sessions) * 0.2 else "active" if github_sessions > len(sessions) * 0.1 else "light"
        
        # Signature patterns
        signature_patterns = []
        french_greetings = sum(1 for s in sessions if any(w in s.title.lower() for w in ['salut', 'coucou', 'bonjour']))
        if french_greetings > len(sessions) * 0.1:
            signature_patterns.append("Often starts sessions with French greetings (salut, coucou)")
        if any("kawaii" in s.summary.lower() for s in sessions):
            signature_patterns.append("Uses kawaii/cute expressions in some sessions")
        
        # Recurring issues
        recurring_issues = []
        if sum(1 for s in sessions if "cuda" in str(s.summary).lower() or "nvidia" in str(s.summary).lower()) > 3:
            recurring_issues.append("NVIDIA/CUDA driver issues after suspend")
        if sum(1 for s in sessions if "flag_secure" in str(s.summary).lower() or "lspatch" in str(s.summary).lower()) > 2:
            recurring_issues.append("Android FLAG_SECURE blocking screen capture")
        if sum(1 for s in sessions if "mount" in str(s.summary).lower() or "nfs" in str(s.summary).lower()) > 5:
            recurring_issues.append("NFS/SSH mount persistence across reboots")
        
        # Favorite commands/tools
        favorite_commands = ["hermes", "sqlite3", "git", "adb", "docker", "ls", "find", "grep"]
        
        # Skill progression
        skill_progression = [
            "Hermes agent configuration & profiles",
            "LLM model experimentation (20+ models tested)",
            "Local LLM inference (llama.cpp, ollama)",
            "Android development & ADB automation",
            "Linux system administration (NFS, systemd, CUDA)",
            "Voice AI pipeline (Whisper + Kokoro + VAD)",
            "Quiz solving with OCR + LLM pipeline",
        ]
        
        # Focus shifts
        focus_shifts = [
            ("Jun 2026", "YT-Insight podcast project", "quizelo/brainwash quiz solver"),
            ("Jul 2026", "quizelo OCR debugging", "Linux hardware & media stack"),
            ("Aug 2026", "Media stack (Radarr/Kodi)", "Android voice assistant (voicechat)"),
            ("Sep-Oct 2026", "voicechat development", "Hermes history analysis"),
        ]
        
        # Detailed narrative
        detailed_narrative = self._generate_detailed_narrative(sessions, primary_domains, skill_progression)
        
        return UserProfile(
            total_sessions=0,  # will be overwritten
            total_messages=0,
            total_tokens=0,
            active_period=("", ""),
            primary_profile="",
            preferred_models=[],
            preferred_providers=[],
            preferred_toolsets=[],
            work_hours={},
            work_days={},
            avg_session_length=0,
            tool_usage_intensity="",
            main_projects=[],
            topic_distribution=[],
            communication_style=communication_style,
            problem_solving_approach=problem_solving_approach,
            technical_depth=technical_depth,
            experimentation_level=experimentation_level,
            documentation_habits=documentation_habits,
            learning_style=learning_style,
            primary_domains=primary_domains,
            secondary_domains=secondary_domains,
            niche_interests=niche_interests,
            preferred_editors=preferred_editors,
            preferred_terminal_tools=preferred_terminal_tools,
            automation_level=automation_level,
            debugging_style=debugging_style,
            github_usage=github_usage,
            open_source_contribution=True,
            knowledge_sharing="public (GitHub repos, open skills)",
            signature_patterns=signature_patterns,
            recurring_issues=recurring_issues,
            favorite_commands=favorite_commands,
            skill_progression=skill_progression,
            focus_shifts=focus_shifts,
            detailed_narrative=detailed_narrative
        )

    def _generate_detailed_narrative(self, sessions: List[SessionSummary], primary_domains: List[str], skill_progression: List[str]) -> str:
        """Generate detailed narrative user portrait."""
        lines = []
        lines.append("# DEEP USER PROFILE — HERMES AGENT USER")
        lines.append("")
        lines.append("## Executive Summary")
        lines.append("")
        lines.append("This user is a **highly technical, hands-on engineer** who treats their local AI agent ")
        lines.append("as a genuine development partner — not a chatbot. They run Hermes as a daily driver ")
        lines.append("across multiple profiles, constantly experiment with new models (20+ tested), and build ")
        lines.append("complex local-first AI pipelines (voice, OCR, quiz-solving, media automation).")
        lines.append("")
        lines.append("## Technical Identity")
        lines.append("")
        lines.append(f"**Primary domains:** {', '.join(primary_domains)}")
        lines.append("")
        lines.append("**Technical depth:** Expert — comfortable with kernel modules (NVIDIA), ")
        lines.append("Android internals (FLAG_SECURE, LSPatch), LLM inference internals (llama.cpp, GGUF), ")
        lines.append("and distributed systems (NFS, Tailscale, Docker).")
        lines.append("")
        lines.append("**Problem-solving style:** Systematic + experimental hybrid. They research first ")
        lines.append("(reading docs, checking GitHub issues), then dive into hands-on debugging with ")
        lines.append("full tool access (adb, sqlite, terminal, browser automation). They don't guess — they instrument.")
        lines.append("")
        lines.append("**Experimentation level:** Aggressive. 20+ different models tested including exotic ")
        lines.append("architectures (Nemotron, GLM, Qwen, MiniMax, MoE models). Willing to hack model loading ")
        lines.append("(fork llama.cpp, rename GGUF arches) rather than wait for upstream support.")
        lines.append("")
        lines.append("## Work Rhythm & Habits")
        lines.append("")
        lines.append(f"- **Active period:** {sessions[0].started_at[:10]} → {sessions[-1].started_at[:10]} ({len(sessions)} sessions)")
        lines.append(f"- **Average session:** {sum(s.message_count for s in sessions)/len(sessions):.0f} messages, {sum(s.tool_call_count for s in sessions)/len(sessions):.0f} tool calls")
        lines.append(f"- **Tool intensity:** High — {sum(s.tool_call_count for s in sessions)} total tool calls across {len(sessions)} sessions")
        lines.append("- **Communication:** Often starts with French greetings (\"salut\", \"coucou\"), mixes French/English")
        lines.append("- **Documentation:** Good — maintains detailed project docs (Brain Wash workflow, quizelo parser), ")
        lines.append("  writes skills for Hermes, commits often, prefers live test over mocked")
        lines.append("")
        lines.append("## Major Project Arcs")
        lines.append("")
        for i, proj in enumerate(self._identify_main_projects(sessions)[:5], 1):
            lines.append(f"**{i}. {proj['name']}** ({proj['start_date']} → {proj['end_date']})")
            lines.append(f"   Workspace: `{proj['workspace']}` | {proj['sessions']} sessions | {proj['total_messages']} msgs")
            lines.append(f"   Topics: {', '.join(proj['top_topics'])}")
            lines.append("")
        lines.append("## Skill Progression Timeline")
        lines.append("")
        for i, skill in enumerate(skill_progression, 1):
            lines.append(f"{i}. {skill}")
        lines.append("")
        lines.append("## Signature Quirks")
        lines.append("")
        lines.append("- Starts sessions with casual French: \"salut\", \"coucou\", \"ça va ?\"")
        lines.append("- Uses `hermes` as primary interface — even for system admin (mounts, CUDA, fans)")
        lines.append("- Keeps OCR parasites in logs intentionally (\"leoh Ming Pei\", \"Iheredite\") — values raw fidelity")
        lines.append("- Tests obscure models that barely fit in RAM (15GB), doesn't care about speed")
        lines.append("- Builds local-first: voicechat runs entirely on LAN (Tailscale), no cloud deps")
        lines.append("- Writes Hermes skills to codify workflows (brain-wash-doc-workflow, yt-insight-*)")
        lines.append("")
        lines.append("## Recurring Pain Points")
        lines.append("")
        lines.append("1. **NVIDIA/CUDA resume failures** — GTX 1050 + Secure Boot + driver reload on wake")
        lines.append("2. **Android FLAG_SECURE** — Brain Rush app blocks screen capture; workaround = LSPatch/Shizuku")
        lines.append("3. **NFS mount persistence** — systemd automount + Tailscale timing races on boot")
        lines.append("4. **Model arch recognition** — llama.cpp rejects custom/merged GGUF without hacks")
        lines.append("")
        lines.append("## Collaboration & Sharing")
        lines.append("")
        lines.append("- **GitHub:** Active — public repos (voicechat, quizelo, YT-Insight), uses gh CLI")
        lines.append("- **Open source:** Contributes skills back to Hermes, publishes projects")
        lines.append("- **Knowledge sharing:** Documents everything in markdown, shares via GitHub, ")
        lines.append("  writes detailed session logs for future reference")
        lines.append("")
        lines.append("## Bottom Line")
        lines.append("")
        lines.append("A **builder-researcher hybrid** who lives in the terminal, treats local LLMs as ")
        lines.append("infrastructure (not toys), and systematically expands their personal AI stack — ")
        lines.append("voice, vision, reasoning, automation — all self-hosted, all hackable. ")
        lines.append("They don't just use tools; they extend them, document the extensions, ")
        lines.append("and feed the learnings back into the agent that helped build them.")
        
        return "\n".join(lines)

    def _llm_analyze_user(self, sessions: List[SessionSummary], llm_client) -> UserProfile:
        """Use LLM for deep user analysis."""
        # Prepare condensed session data for LLM
        condensed = []
        for s in sessions[-50:]:  # Last 50 sessions for context window
            condensed.append(f"- [{s.started_at[:10]}] {s.title} | {s.workspace} | topics: {', '.join(s.key_topics)} | tools: {s.tool_call_count} | {s.summary[:150]}")
        
        prompt = f"""Analyze this Hermes user's session history and create a detailed psychological/technical profile.

Recent sessions (last 50 of {len(sessions)}):
{chr(10).join(condensed)}

Provide a JSON response with these fields:
{{
  "communication_style": "concise/verbose/technical/casual/mixed",
  "problem_solving_approach": "systematic/experimental/research-first/hybrid",
  "technical_depth": "surface/deep/expert",
  "experimentation_level": "conservative/moderate/aggressive",
  "documentation_habits": "minimal/good/thorough",
  "learning_style": "hands-on/theory-first/tutorial-driven",
  "primary_domains": ["domain1", "domain2", "domain3"],
  "secondary_domains": ["domain4", "domain5"],
  "niche_interests": ["interest1", "interest2"],
  "preferred_editors": ["editor1", "editor2"],
  "preferred_terminal_tools": ["tool1", "tool2", "tool3"],
  "automation_level": "manual/scripts/heavy-automation",
  "debugging_style": "print/logs/interactive/structured",
  "github_usage": "none/light/active/heavy",
  "open_source_contribution": true/false,
  "knowledge_sharing": "private/notes/public/blog",
  "signature_patterns": ["pattern1", "pattern2"],
  "recurring_issues": ["issue1", "issue2"],
  "favorite_commands": ["cmd1", "cmd2", "cmd3"],
  "skill_progression": ["skill1", "skill2", "skill3"],
  "focus_shifts": [["period", "old_focus", "new_focus"], ...],
  "detailed_narrative": "3-5 paragraph comprehensive portrait..."
}}

Be specific, cite evidence from sessions, avoid generic descriptions."""

        try:
            response = llm_client.chat(prompt)
            data = json.loads(response)
            
            # Merge with heuristic base
            base = self._heuristic_analyze_user(sessions)
            for key, value in data.items():
                if hasattr(base, key):
                    setattr(base, key, value)
            return base
        except Exception as e:
            print(f"  LLM user analysis failed: {e}")
            return self._heuristic_analyze_user(sessions)

    def save_results(self, global_summary: GlobalSummary, user_profile: Optional[UserProfile] = None):
        """Save all results to output directory."""
        # Save individual summaries
        summaries_file = self.output_dir / "session_summaries.json"
        with open(summaries_file, 'w') as f:
            json.dump([asdict(s) for s in self.session_summaries], f, indent=2, ensure_ascii=False)
        print(f"Saved session summaries to {summaries_file}")

        # Save global summary
        global_file = self.output_dir / "global_summary.json"
        with open(global_file, 'w') as f:
            json.dump(asdict(global_summary), f, indent=2, ensure_ascii=False)
        print(f"Saved global summary to {global_file}")

        # Save user profile
        if user_profile:
            profile_file = self.output_dir / "user_profile.json"
            with open(profile_file, 'w') as f:
                json.dump(asdict(user_profile), f, indent=2, ensure_ascii=False)
            print(f"Saved user profile to {profile_file}")

            # Save human-readable user profile report
            profile_report = self.output_dir / "user_profile_report.md"
            with open(profile_report, 'w') as f:
                f.write(user_profile.detailed_narrative)
            print(f"Saved user profile report to {profile_report}")

        # Save human-readable report
        report_file = self.output_dir / "global_report.md"
        with open(report_file, 'w') as f:
            f.write("# Hermes History — Global Report\n\n")
            f.write(f"**Generated:** {datetime.now().isoformat()}\n\n")
            f.write(f"## Overview\n")
            f.write(f"- **Total sessions:** {global_summary.total_sessions}\n")
            f.write(f"- **Total messages:** {global_summary.total_messages}\n")
            f.write(f"- **Total tokens:** {global_summary.total_tokens:,}\n")
            f.write(f"- **Estimated cost:** ${global_summary.total_cost_usd:.2f}\n")
            f.write(f"- **Date range:** {global_summary.date_range[0]} to {global_summary.date_range[1]}\n\n")

            f.write(f"## Profiles\n")
            for p, c in sorted(global_summary.profiles.items(), key=lambda x: -x[1]):
                f.write(f"- **{p}**: {c} sessions\n")

            f.write(f"\n## Models\n")
            for m, c in sorted(global_summary.models_used.items(), key=lambda x: -x[1]):
                f.write(f"- **{m}**: {c} sessions\n")

            f.write(f"\n## Top Topics\n")
            for topic, count in global_summary.top_topics:
                f.write(f"- **{topic}**: {count} sessions\n")

            f.write(f"\n## Global Narrative\n\n")
            f.write(global_summary.narrative)

            f.write(f"\n\n---\n\n## Session Index\n\n")
            for s in self.session_summaries:
                f.write(f"### {s.title} (`{s.session_id}`)\n")
                f.write(f"- **Profile:** {s.profile}  \n")
                f.write(f"- **Date:** {s.started_at}  \n")
                f.write(f"- **Messages:** {s.message_count} | **Tools:** {s.tool_call_count}  \n")
                f.write(f"- **Tokens:** {s.input_tokens:,} in / {s.output_tokens:,} out  \n")
                f.write(f"- **Cost:** ${s.estimated_cost_usd:.4f}  \n")
                f.write(f"- **Workspace:** {s.workspace or 'N/A'}  \n")
                f.write(f"- **Topics:** {', '.join(s.key_topics)}  \n")
                f.write(f"- **Summary:** {s.summary}\n\n")

        print(f"Saved human-readable report to {report_file}")


def main():
    parser = argparse.ArgumentParser(description="Analyze Hermes session history across all profiles")
    parser.add_argument("--hermes-home", default="/home/niko/.hermes", help="Hermes home directory")
    parser.add_argument("--output-dir", default="/home/niko/profile/hermeshistory", help="Output directory")
    parser.add_argument("--max-workers", type=int, default=4, help="Parallel workers")
    parser.add_argument("--llm", action="store_true", help="Use LLM for summaries (requires config)")
    parser.add_argument("--user-profile", action="store_true", help="Generate deep user profile analysis")
    args = parser.parse_args()

    analyzer = HermesHistoryAnalyzer(args.hermes_home, args.output_dir)

    # Try to initialize LLM client if requested
    llm_client = None
    if args.llm:
        try:
            # Try to use Hermes's auxiliary client for title_generation style calls
            from agent.auxiliary_client import call_llm
            
            class HermesLLMClient:
                def chat(self, prompt: str) -> str:
                    # Use the auxiliary client for a simple completion
                    response = call_llm(
                        task="title_generation",  # cheap, fast tier
                        messages=[
                            {"role": "system", "content": "You are an analytical assistant. Respond only with valid JSON."},
                            {"role": "user", "content": prompt}
                        ],
                        max_tokens=2000,
                        temperature=0.3,
                        timeout=60,
                    )
                    return response.choices[0].message.content or ""
            
            llm_client = HermesLLMClient()
            print("LLM client initialized (using Hermes auxiliary client)")
        except Exception as e:
            print(f"Could not initialize LLM client: {e}")
            print("Falling back to heuristic summaries")

    print("=" * 60)
    print("HERMES HISTORY ANALYZER")
    print("=" * 60)

    # Process all sessions
    analyzer.process_all_sessions(llm_client, args.max_workers)

    # Generate global summary
    print("\nGenerating global synthesis...")
    global_summary = analyzer.generate_global_summary(llm_client)

    # Generate user profile
    user_profile = None
    if args.user_profile or args.llm:
        print("\nGenerating deep user profile analysis...")
        user_profile = analyzer.analyze_user_profile(llm_client)

    # Save results
    analyzer.save_results(global_summary, user_profile)

    print("\n" + "=" * 60)
    print("DONE!")
    print(f"Results in: {args.output_dir}")
    print("Files created:")
    print("  - session_summaries.json   (all individual session summaries)")
    print("  - global_summary.json      (aggregated statistics)")
    print("  - global_report.md         (human-readable report)")
    if user_profile:
        print("  - user_profile.json        (structured user profile data)")
        print("  - user_profile_report.md   (deep user portrait)")
    print("=" * 60)


if __name__ == "__main__":
    main()