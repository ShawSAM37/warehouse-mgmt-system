"""SQLAlchemy ORM models for the warehouse management system."""
from datetime import datetime
from typing import Any, Dict

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from ..shared.enums import (
    ActiveStatus,
    AnomalyStatus,
    AnomalyType,
    DocumentCategory,
    InspectionType,
    POStatus,
    QualityCheckResult,
    SeverityLevel,
    StockType,
    StorageType,
    TransactionType,
    UnitOfMeasurement,
)
from ..utils.db import Base


class _DictMixin:
    def model_dump(self) -> Dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}

    def dict(self) -> Dict[str, Any]:
        return self.model_dump()


class Product(Base, _DictMixin):
    __tablename__ = "products"

    product_code = Column(String(20), primary_key=True, index=True)
    handling_unit = Column(String(20), nullable=True)
    unit_of_measurement = Column(String(20), nullable=False)
    description = Column(String(255), nullable=True)
    hsn_sac_code = Column(String(20), nullable=True)
    default_shelf_life_days = Column(Integer, nullable=True)
    weight_per_unit = Column(Float, nullable=True)
    volume_per_unit = Column(Float, nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)

    batches = relationship("InventoryBatch", back_populates="product")


class StorageLocation(Base, _DictMixin):
    __tablename__ = "storage_locations"

    storage_bin = Column(String(20), primary_key=True, index=True)
    storage_type = Column(String(30), nullable=False)
    capacity_total = Column(Float, nullable=False)
    capacity_available = Column(Float, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    zone = Column(String(50), nullable=True)
    aisle = Column(String(10), nullable=True)
    rack = Column(String(10), nullable=True)
    level = Column(String(10), nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)

    batches = relationship("InventoryBatch", back_populates="storage_location")


class Supplier(Base, _DictMixin):
    __tablename__ = "suppliers"

    supplier_id = Column(String(20), primary_key=True, index=True)
    supplier_name = Column(String(100), nullable=False)
    partner_number = Column(String(20), nullable=True)
    contact_person = Column(String(100), nullable=True)
    email = Column(String(255), nullable=True)
    phone = Column(String(30), nullable=True)
    address = Column(String(255), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)

    purchase_orders = relationship("PurchaseOrder", back_populates="supplier")


class InventoryBatch(Base, _DictMixin):
    __tablename__ = "inventory_batches"

    batch_number = Column(String(50), primary_key=True, index=True)
    product_code = Column(String(20), ForeignKey("products.product_code"), nullable=False, index=True)
    storage_type = Column(String(30), nullable=False)
    storage_bin = Column(String(20), ForeignKey("storage_locations.storage_bin"), nullable=False, index=True)
    quantity = Column(Float, nullable=False)
    document_number = Column(String(50), nullable=True)
    unit_of_measurement = Column(String(20), nullable=False)
    stock_type = Column(String(30), default=StockType.UNRESTRICTED.value, nullable=False)
    goods_receipt_date = Column(DateTime, nullable=False)
    goods_receipt_time = Column(DateTime, nullable=True)
    restricted_use = Column(Boolean, default=False, nullable=False)
    country_of_origin = Column(String(10), nullable=True)
    sale_order_number = Column(String(50), nullable=True)
    sale_order_line_number = Column(String(50), nullable=True)
    inspection_id_type = Column(String(50), nullable=True)
    quality_inspection_number = Column(String(50), nullable=True)
    expiry_date = Column(DateTime, nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    handling_unit_id = Column(String(50), nullable=True)
    higher_level_hu = Column(String(50), nullable=True)
    highest_level_hu = Column(String(50), nullable=True)
    packet_quantity = Column(Float, nullable=True)
    quantity_as_shipped = Column(Float, nullable=True)
    document_category = Column(String(20), nullable=True)
    loading_weight = Column(Float, nullable=True)
    loading_volume = Column(Float, nullable=True)
    capacity_consumed = Column(Float, nullable=True)
    capacity_left = Column(Float, nullable=True)
    serial_number = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)

    product = relationship("Product", back_populates="batches")
    storage_location = relationship("StorageLocation", back_populates="batches")
    transactions = relationship("InventoryTransaction", back_populates="batch")
    quality_checks = relationship("QualityCheck", back_populates="batch")


class InventoryTransaction(Base, _DictMixin):
    __tablename__ = "inventory_transactions"

    transaction_id = Column(String(50), primary_key=True, index=True)
    batch_number = Column(String(50), ForeignKey("inventory_batches.batch_number"), nullable=False, index=True)
    transaction_type = Column(String(30), nullable=False)
    quantity = Column(Float, nullable=False)
    transaction_date = Column(DateTime, default=datetime.now, nullable=False)
    reference_document = Column(String(100), nullable=True)
    from_location = Column(String(20), nullable=True)
    to_location = Column(String(20), nullable=True)
    performed_by = Column(String(100), nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)

    batch = relationship("InventoryBatch", back_populates="transactions")


class PurchaseOrder(Base, _DictMixin):
    __tablename__ = "purchase_orders"

    po_number = Column(String(30), primary_key=True, index=True)
    supplier_id = Column(String(20), ForeignKey("suppliers.supplier_id"), nullable=False, index=True)
    order_date = Column(DateTime, nullable=False)
    expected_delivery_date = Column(DateTime, nullable=True)
    status = Column(String(30), default=POStatus.OPEN.value, nullable=False)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)

    supplier = relationship("Supplier", back_populates="purchase_orders")
    line_items = relationship("PurchaseOrderLineItem", back_populates="purchase_order")


class PurchaseOrderLineItem(Base, _DictMixin):
    __tablename__ = "purchase_order_line_items"

    po_line_item_id = Column(String(40), primary_key=True, index=True)
    po_number = Column(String(30), ForeignKey("purchase_orders.po_number"), nullable=False, index=True)
    product_code = Column(String(20), ForeignKey("products.product_code"), nullable=False, index=True)
    ordered_quantity = Column(Float, nullable=False)
    unit_price = Column(Float, nullable=True)
    received_quantity = Column(Float, default=0.0, nullable=False)
    status = Column(String(30), default=POStatus.OPEN.value, nullable=False)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)

    purchase_order = relationship("PurchaseOrder", back_populates="line_items")
    product = relationship("Product")


class QualityCheck(Base, _DictMixin):
    __tablename__ = "quality_checks"

    inspection_id = Column(String(30), primary_key=True, index=True)
    batch_number = Column(String(50), ForeignKey("inventory_batches.batch_number"), nullable=False, index=True)
    inspection_type = Column(String(50), nullable=False)
    inspection_date = Column(DateTime, default=datetime.now, nullable=False)
    inspector = Column(String(100), nullable=True)
    result = Column(String(20), default=QualityCheckResult.PENDING.value, nullable=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)

    batch = relationship("InventoryBatch", back_populates="quality_checks")


class AnomalyDetection(Base, _DictMixin):
    __tablename__ = "anomaly_detections"

    anomaly_id = Column(String(30), primary_key=True, index=True)
    detection_timestamp = Column(DateTime, default=datetime.now, nullable=False)
    anomaly_type = Column(String(50), nullable=False)
    related_entity_id = Column(String(50), nullable=True)
    severity = Column(String(20), nullable=False)
    description = Column(Text, nullable=False)
    status = Column(String(20), default=AnomalyStatus.NEW.value, nullable=False)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)


class ForecastResult(Base, _DictMixin):
    __tablename__ = "forecast_results"

    forecast_id = Column(String(40), primary_key=True, index=True)
    product_code = Column(String(20), ForeignKey("products.product_code"), nullable=False)
    forecast_date = Column(DateTime, nullable=False)
    forecast_period = Column(String(20), nullable=False)
    predicted_quantity = Column(Float, nullable=False)
    confidence_interval_lower = Column(Float, nullable=False)
    confidence_interval_upper = Column(Float, nullable=False)
    model_version = Column(String(50), nullable=False)
    model_accuracy = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)


class InventorySnapshot(Base, _DictMixin):
    __tablename__ = "inventory_snapshots"

    snapshot_id = Column(String(50), primary_key=True, index=True)
    snapshot_date = Column(Date, nullable=False)
    product_code = Column(String(20), nullable=False)
    total_quantity = Column(Float, nullable=False)
    bins_count = Column(Integer, nullable=False)
    storage_types = Column(JSON, nullable=False)
    oldest_batch_date = Column(DateTime, nullable=False)
    nearest_expiry_date = Column(DateTime, nullable=True)
    days_of_supply = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)


__all__ = [
    "ActiveStatus",
    "AnomalyDetection",
    "AnomalyStatus",
    "AnomalyType",
    "DocumentCategory",
    "ForecastResult",
    "InspectionType",
    "InventoryBatch",
    "InventorySnapshot",
    "InventoryTransaction",
    "POStatus",
    "Product",
    "PurchaseOrder",
    "PurchaseOrderLineItem",
    "QualityCheck",
    "QualityCheckResult",
    "SeverityLevel",
    "StockType",
    "StorageLocation",
    "StorageType",
    "Supplier",
    "TransactionType",
    "UnitOfMeasurement",
]
