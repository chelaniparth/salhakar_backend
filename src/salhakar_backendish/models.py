"""SQLAlchemy models for the Legal Platform."""

from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Time,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


# ===== User Authentication and Management Models =====


class UserType(Base):
    """UserTypes table - defines different types of users."""

    __tablename__ = "usertypes"

    typecode = Column("typecode", Integer, primary_key=True)
    typename = Column("typename", String(50), nullable=False)
    typedescription = Column("typedescription", String(255))

    users = relationship("User", back_populates="user_type_rel")


class User(Base):
    """Users table - main authentication table."""

    __tablename__ = "users"

    userid = Column("userid", Integer, primary_key=True, autoincrement=True)
    email = Column("email", String(255), unique=True, nullable=False, index=True)
    password = Column("password", String(255), nullable=False)
    usertype = Column(
        "usertype", Integer, ForeignKey("usertypes.typecode"), nullable=False, index=True
    )
    createdat = Column("createdat", DateTime, default=datetime.utcnow)
    avatar_id = Column("avatar_id", Integer, nullable=True)  # Avatar ID (1000-1014)

    user_type_rel = relationship("UserType", back_populates="users")
    student_registration = relationship(
        "StudentRegistration", back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    lawyer = relationship(
        "Lawyer", back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    corporate = relationship(
        "Corporate", back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    other_user = relationship(
        "OtherUser", back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    sessions = relationship("UserSession", back_populates="user", cascade="all, delete-orphan")


class StudentRegistration(Base):
    """Student_Registration table - stores student-specific information."""

    __tablename__ = "student"

    studentid = Column("studentid", Integer, primary_key=True, autoincrement=True)
    userid = Column(
        "userid",
        Integer,
        ForeignKey("users.userid", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    name = Column("name", String(255), nullable=False)
    mobile = Column("mobile", String(20))
    uniname = Column("uniname", String(255))
    unimail = Column("unimail", String(255))
    graduationyear = Column("graduationyear", Integer)

    user = relationship("User", back_populates="student_registration")


class Profile(Base):
    """Profile table."""

    __tablename__ = "profile"

    id = Column(Integer, primary_key=True, autoincrement=True)
    profile = Column(String, nullable=False, unique=True)
    p_s3_url = Column(String(255), nullable=True)


class Lawyer(Base):
    """Lawyer table - stores lawyer-specific information."""

    __tablename__ = "lawyer"

    lawyerid = Column("lawyerid", Integer, primary_key=True, autoincrement=True)
    userid = Column(
        "userid",
        Integer,
        ForeignKey("users.userid", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    name = Column("name", String(255), nullable=False)
    mobile = Column("mobile", String(20))
    email = Column("email", String(255))
    city = Column("city", String(100))
    barid = Column("barid", String(100))

    user = relationship("User", back_populates="lawyer")


class Corporate(Base):
    """Corporate table - stores corporate/business information."""

    __tablename__ = "corporate"

    corporateid = Column("corporateid", Integer, primary_key=True, autoincrement=True)
    userid = Column(
        "userid",
        Integer,
        ForeignKey("users.userid", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    companyname = Column("companyname", String(255), nullable=False)
    mobile = Column("mobile", String(20))
    email = Column("email", String(255))
    city = Column("city", String(100))
    registeredid = Column("registeredid", String(100))
    companysize = Column("companysize", String(20))

    user = relationship("User", back_populates="corporate")


class OtherUser(Base):
    """Other_Users table - stores information for other professional users."""

    __tablename__ = "other_users"

    otheruserid = Column("otheruserid", Integer, primary_key=True, autoincrement=True)
    userid = Column(
        "userid",
        Integer,
        ForeignKey("users.userid", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    name = Column("name", String(255), nullable=False)
    email = Column("email", String(255))
    professiontype = Column("professiontype", String(100))

    user = relationship("User", back_populates="other_user")


class UserSession(Base):
    """User_Sessions table - tracks user login sessions and activity."""

    __tablename__ = "user_sessions"

    sessionid = Column("sessionid", Integer, primary_key=True, autoincrement=True)
    userid = Column(
        "userid",
        Integer,
        ForeignKey("users.userid", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    ipaddress = Column("ipaddress", String(45), index=True)
    useragent = Column("useragent", String(255))
    logintime = Column("logintime", DateTime, default=datetime.utcnow, index=True)
    logouttime = Column("logouttime", DateTime, nullable=True)
    sessiontoken = Column("sessiontoken", String(255))
    isactive = Column("isactive", Boolean, default=True, index=True)
    country = Column("country", String(100))
    city = Column("city", String(100))
    device = Column("device", String(50))

    user = relationship("User", back_populates="sessions")


# ===== Legal Database Models =====


class BsaIeaMapping(Base):
    """BSA to IEA mapping table."""

    __tablename__ = "bsa_iea_mapping"

    id = Column(Integer, primary_key=True)
    bsa_section = Column(String)
    iea_section = Column(String)
    subject = Column(String, nullable=False)
    summary = Column(String, nullable=False)


class BnsIpcMapping(Base):
    """BNS to IPC mapping table."""

    __tablename__ = "bns_ipc_mapping"

    id = Column(Integer, primary_key=True)
    bns_section = Column(String)
    ipc_section = Column(String)
    subject = Column(String, nullable=False)
    summary = Column(String, nullable=False)


class BnssCrpcMapping(Base):
    """BNSS to CrPC mapping table."""

    __tablename__ = "bnss_crpc_mapping"

    id = Column(Integer, primary_key=True)
    bnss_section = Column(String)
    crpc_section = Column(String)
    subject = Column(String)
    summary = Column(String)


class Judgements(Base):
    """High Court judgments (cases) table."""

    __tablename__ = "cases"

    id = Column(Integer, primary_key=True)
    court_code = Column(String)
    title = Column(String)
    description = Column(String)
    judge = Column(String)
    pdf_link = Column(String)
    cnr = Column(String)
    date_of_registration = Column(Date)
    disposal_nature = Column(String)
    court = Column(String)
    year = Column(Integer)
    bench = Column(String)
    decision_date = Column(Date)
    court_name = Column(String)


class SuperiorCourtJudgements(Base):
    """Supreme Court judgments table."""

    __tablename__ = "supreme_court"

    id = Column(Integer, primary_key=True)
    case_id = Column(String)
    title = Column(Text)
    petitioner = Column(Text)
    respondent = Column(Text)
    description = Column(Text)
    judge = Column(Text)
    author_judge = Column(String)
    citation = Column(Text)
    cnr = Column(Text)
    decision_date = Column(Date)
    disposal_nature = Column(Text)
    court = Column(Text)
    available_languages = Column(Text)
    path = Column(Text)
    nc_display = Column(Text)
    year = Column(Integer)
    ai_summary = Column(JSONB, nullable=True)


class CourtMapping(Base):
    """Court code to name mapping table."""

    __tablename__ = "court_mapping"

    court_code = Column(String, primary_key=True)
    court_name = Column(String)


class IndianJudgements(Base):
    """Indian judgments table (unified)."""

    __tablename__ = "indian_judgments"

    id = Column(Integer, primary_key=True)
    court_code = Column(String)
    title = Column(String)
    description = Column(String)
    judge = Column(String)
    pdf_link = Column(String)
    cnr = Column(String)
    date_of_registration = Column(String)
    disposal_nature = Column(String)
    bench = Column(String)
    decision_date = Column(Date)
    court = Column(String)
    ai_summary = Column(JSONB, nullable=True)

    bookmarks = relationship(
        "UserBookmarkedJudgements", back_populates="indian_judgement", cascade="all, delete-orphan"
    )


# ===== Enhanced Law Mapping Models =====


class BnsIpcEnhanced(Base):
    """Enhanced BNS to IPC mapping with exact text."""

    __tablename__ = "bns_ipc_enhanced"

    id = Column(Integer, primary_key=True)
    bns_section = Column(String)
    ipc_section = Column(String)
    subject = Column(String)
    summary = Column(String)
    bns_text_exact = Column(String)
    ipc_text_exact = Column(String)
    ai_summary = Column(JSONB, nullable=True)


class BsaIeaEnhanced(Base):
    """Enhanced BSA to IEA mapping with exact text."""

    __tablename__ = "bsa_iea_enhanced"

    id = Column(Integer, primary_key=True)
    bsa_section = Column(String)
    iea_section = Column(String)
    subject = Column(String)
    summary = Column(String)
    bsa_text_exact = Column(String)
    iea_text_exact = Column(String)
    ai_summary = Column(JSONB, nullable=True)


class BnssCrpcEnhanced(Base):
    """Enhanced BNSS to CrPC mapping with exact text."""

    __tablename__ = "bnss_crpc_enhanced"

    id = Column(Integer, primary_key=True)
    bnss_section = Column(String)
    crpc_section = Column(String)
    subject = Column(String)
    summary = Column(String)
    bnss_text_exact = Column(String)
    crpc_text_exact = Column(String)
    ai_summary = Column(JSONB, nullable=True)


# ===== Acts Models =====


class CentralActs(Base):
    """Central legislation acts table."""

    __tablename__ = "legislation_central"

    id = Column(Integer, primary_key=True)
    act_number = Column(String)
    short_title = Column(String)
    long_title = Column(String)
    year = Column(String)
    enactment_date = Column(Date)
    enforcement_date = Column(String)
    ministry = Column(String)
    department = Column(String)
    act_id = Column(String)
    ref_act_id = Column(String)
    pdf_url = Column(String)
    pdf_urls = Column(String)
    source = Column(String)
    s3_pdf_url = Column(String)
    s3_metadata_url = Column(String)


class StateActs(Base):
    """State legislation acts table."""

    __tablename__ = "legislation_states"

    id = Column(Integer, primary_key=True)
    state = Column(String)
    act_number = Column(String)
    short_title = Column(String)
    long_title = Column(String)
    year = Column(String)
    enactment_date = Column(Date)
    enforcement_date = Column(String)
    ministry = Column(String)
    department = Column(String)
    act_type = Column(String)
    location = Column(String)
    act_id = Column(String)
    ref_act_id = Column(String)
    pdf_url = Column(String)
    pdf_urls = Column(String)
    source = Column(String)
    s3_pdf_url = Column(String)
    s3_metadata_url = Column(String)


# ===== Bookmark Models =====


class BookmarkFolder(Base):
    """Bookmark folders table."""

    __tablename__ = "bookmark_folders"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(
        Integer, ForeignKey("users.userid", ondelete="CASCADE"), nullable=False, index=True
    )
    name = Column(String(100), nullable=False)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


class UserBookmarkedJudgements(Base):
    """User bookmarked judgments table."""

    __tablename__ = "user_bookmarked_judgements"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.userid"), nullable=False, index=True)
    judgement_id = Column(Integer, ForeignKey("indian_judgments.id"), nullable=False, index=True)
    folder_id = Column(
        Integer, ForeignKey("bookmark_folders.id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at = Column(DateTime, default=datetime.utcnow)

    indian_judgement = relationship("IndianJudgements", back_populates="bookmarks")
    folder = relationship("BookmarkFolder", backref="judgement_bookmarks")


class UserBookmarkedActs(Base):
    """User bookmarked acts table."""

    __tablename__ = "user_bookmarked_acts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.userid"), nullable=False, index=True)
    act_type = Column(String(10), nullable=False)  # 'central' or 'state'
    act_id = Column(Integer, nullable=False, index=True)
    folder_id = Column(
        Integer, ForeignKey("bookmark_folders.id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at = Column(DateTime, default=datetime.utcnow)

    folder = relationship("BookmarkFolder", backref="act_bookmarks")


class UserBookmarkedMappings(Base):
    """User bookmarked law mappings table."""

    __tablename__ = "user_bookmarked_mappings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.userid"), nullable=False, index=True)
    mapping_type = Column(String(10), nullable=False)  # 'bsa_iea', 'bns_ipc', 'bnss_crpc'
    mapping_id = Column(Integer, nullable=False, index=True)
    folder_id = Column(
        Integer, ForeignKey("bookmark_folders.id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at = Column(DateTime, default=datetime.utcnow)

    folder = relationship("BookmarkFolder", backref="mapping_bookmarks")


# ===== Notes / Folders Models =====


class Folder(Base):
    """Notes folders table."""

    __tablename__ = "folders"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(
        Integer, ForeignKey("users.userid", ondelete="CASCADE"), nullable=False, index=True
    )
    name = Column(String(100), nullable=False)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


Index("idx_folders_user_id", Folder.user_id)
Index("uq_folders_user_name", Folder.user_id, Folder.name, unique=True)


class Note(Base):
    """Notes table."""

    __tablename__ = "notes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(
        Integer, ForeignKey("users.userid", ondelete="CASCADE"), nullable=False, index=True
    )
    title = Column(String(200), nullable=False)
    content = Column(Text)
    reference_type = Column(String(50), nullable=False)
    reference_id = Column(Integer, nullable=False)
    reference_data = Column(JSONB)
    folder_id = Column(
        Integer, ForeignKey("folders.id", ondelete="SET NULL"), nullable=True, index=True
    )
    tags = Column(ARRAY(String))
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())
    last_viewed_at = Column(DateTime)

    folder = relationship("Folder", backref="notes")


Index("idx_notes_user_id", Note.user_id)
Index("idx_notes_reference", Note.reference_type, Note.reference_id)
Index("idx_notes_folder_id", Note.folder_id)
Index("idx_notes_created_at", Note.created_at)


# ===== Calendar Model =====


class Calendar(Base):
    """Calendar events table."""

    __tablename__ = "calendar"

    id = Column("id", Integer, primary_key=True, autoincrement=True)
    event_title = Column("event_title", String(255), nullable=False)
    description = Column("description", String(2000))
    date = Column("date", Date, nullable=False)
    time = Column("time", Time, nullable=False)
    created_at = Column("created_at", DateTime, default=datetime.utcnow)
    updated_at = Column("updated_at", DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# ===== Chat / AI Assistant Models =====


class ChatSession(Base):
    """Chat sessions table - stores conversation sessions."""

    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(
        Integer, ForeignKey("users.userid", ondelete="CASCADE"), nullable=False, index=True
    )
    title = Column(String(255), nullable=True)
    created_at = Column(DateTime, server_default=func.now(), index=True)
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())
    last_message_at = Column(DateTime, nullable=True, index=True)
    status = Column(String(20), default="active")
    session_metadata = Column(JSONB, nullable=True)

    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")


class ChatMessage(Base):
    """Chat messages table - stores all messages (user + assistant)."""

    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(
        Integer, ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role = Column(String(20), nullable=False)  # user, assistant, system
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, server_default=func.now(), index=True)
    token_count = Column(Integer, nullable=True)
    model_used = Column(String(100), nullable=True)
    message_metadata = Column(JSONB, nullable=True)

    session = relationship("ChatSession", back_populates="messages")


class ChatAttachment(Base):
    """Chat attachments table."""

    __tablename__ = "chat_attachments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(
        Integer, ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    message_id = Column(
        Integer, ForeignKey("chat_messages.id", ondelete="CASCADE"), nullable=True, index=True
    )
    file_name = Column(String(255), nullable=False)
    file_type = Column(String(100), nullable=True)
    file_size = Column(Integer, nullable=True)
    s3_url = Column(String(500), nullable=True)
    uploaded_at = Column(DateTime, server_default=func.now())


class ChatSettings(Base):
    """Chat settings table - stores user preferences for chat."""

    __tablename__ = "chat_settings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(
        Integer,
        ForeignKey("users.userid", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    default_model = Column(String(100), nullable=True)
    temperature = Column(String(10), nullable=True)
    max_tokens = Column(Integer, nullable=True)
    system_prompt = Column(Text, nullable=True)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


class ChatUsage(Base):
    """Chat usage table - tracks token/API usage."""

    __tablename__ = "chat_usage"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(
        Integer, ForeignKey("users.userid", ondelete="CASCADE"), nullable=False, index=True
    )
    session_id = Column(
        Integer, ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=True, index=True
    )
    tokens_used = Column(Integer, nullable=True)
    cost = Column(String(50), nullable=True)
    model_used = Column(String(100), nullable=True)
    created_at = Column(DateTime, server_default=func.now(), index=True)


class ChatFeedback(Base):
    """Chat feedback table - stores user feedback on responses."""

    __tablename__ = "chat_feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    message_id = Column(
        Integer, ForeignKey("chat_messages.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id = Column(
        Integer, ForeignKey("users.userid", ondelete="CASCADE"), nullable=False, index=True
    )
    rating = Column(String(20), nullable=True)
    feedback_text = Column(Text, nullable=True)
    created_at = Column(DateTime, server_default=func.now())


class SummaryFeedback(Base):
    """Summary feedback table - stores user feedback on AI-generated summaries."""

    __tablename__ = "summary_feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(
        Integer, ForeignKey("users.userid", ondelete="CASCADE"), nullable=False, index=True
    )
    reference_type = Column(String(50), nullable=False, index=True)
    reference_id = Column(Integer, nullable=False, index=True)
    rating = Column(String(20), nullable=True)
    feedback_text = Column(Text, nullable=True)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


# Additional indexes
Index("idx_chat_sessions_user_id", ChatSession.user_id)
Index("idx_chat_sessions_last_message", ChatSession.last_message_at)
Index("idx_chat_messages_session_id", ChatMessage.session_id)
Index("idx_chat_messages_created_at", ChatMessage.created_at)
Index("idx_chat_attachments_session_id", ChatAttachment.session_id)
Index("idx_chat_usage_user_id", ChatUsage.user_id)
Index("idx_chat_usage_created_at", ChatUsage.created_at)
Index("idx_chat_feedback_message_id", ChatFeedback.message_id)
Index("idx_chat_feedback_user_id", ChatFeedback.user_id)
Index("idx_summary_feedback_user_id", SummaryFeedback.user_id)
Index("idx_summary_feedback_reference", SummaryFeedback.reference_type, SummaryFeedback.reference_id)
Index("idx_summary_feedback_created_at", SummaryFeedback.created_at)
Index(
    "uq_summary_feedback_user_ref",
    SummaryFeedback.user_id,
    SummaryFeedback.reference_type,
    SummaryFeedback.reference_id,
    unique=True,
)
