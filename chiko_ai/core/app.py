"""
CHIKO AI — Flask Application Factory
Creates and configures the Flask application with all extensions and blueprints.
"""

from flask import Flask

from config import Config
from core.extensions import db, socketio, cors
from core.database import init_db
from core.logger_system import get_logger

logger = get_logger("app")


def create_app() -> Flask:
    """Create and configure the Flask application using the factory pattern."""
    app = Flask(
        __name__,
        template_folder=str(Config.BASE_DIR / "templates"),
        static_folder=str(Config.BASE_DIR / "static"),
    )

    app.config.from_object(Config)

    _init_extensions(app)
    _register_blueprints(app)
    _register_error_handlers(app)

    with app.app_context():
        init_db(app)

    logger.info("app_created", debug=Config.DEBUG, broker=Config.BROKER_TYPE)
    return app


def _init_extensions(app: Flask) -> None:
    """Initialize all Flask extensions."""
    db.init_app(app)
    socketio.init_app(app)
    cors.init_app(app, resources={r"/api/*": {"origins": "*"}})


def _register_blueprints(app: Flask) -> None:
    """Register all API route blueprints."""
    from api.routes_dashboard import dashboard_bp
    from api.routes_trade import trade_bp
    from api.routes_ai import ai_bp
    from api.routes_settings import settings_bp
    from api.routes_analytics import analytics_bp

    app.register_blueprint(dashboard_bp, url_prefix="/api/v1")
    app.register_blueprint(trade_bp, url_prefix="/api/v1")
    app.register_blueprint(ai_bp, url_prefix="/api/v1")
    app.register_blueprint(settings_bp, url_prefix="/api/v1")
    app.register_blueprint(analytics_bp, url_prefix="/api/v1")

    @app.route("/")
    def index():
        from flask import render_template
        return render_template("index.html")


def _register_error_handlers(app: Flask) -> None:
    """Register global error handlers returning JSON."""

    @app.errorhandler(404)
    def not_found(error):
        return {"success": False, "error": "Resource not found"}, 404

    @app.errorhandler(500)
    def internal_error(error):
        logger.error("internal_server_error", error=str(error))
        return {"success": False, "error": "Internal server error"}, 500

    @app.errorhandler(400)
    def bad_request(error):
        return {"success": False, "error": "Bad request"}, 400

    @app.errorhandler(405)
    def method_not_allowed(error):
        return {"success": False, "error": "Method not allowed"}, 405
