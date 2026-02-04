"""
Dataset downloading utilities.
Downloads and prepares benchmark datasets.
"""

import os
import logging
from pathlib import Path
from typing import Optional
import urllib.request
import zipfile

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


class DatasetDownloader:
    """Downloads and prepares benchmark datasets."""
    
    # Dataset URLs
    DATASET_URLS = {
        "etth1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
        "etth2": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv",
        "ettm1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv",
        "ettm2": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm2.csv",
        # Traffic and Weather need different handling - use GluonTS or custom download
    }
    
    def __init__(self, data_dir: str = "data/raw"):
        """
        Initialize downloader.
        
        Args:
            data_dir: Directory to store downloaded datasets
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def download_etth1(self, force: bool = False) -> Path:
        """
        Download ETTh1 dataset.
        
        Args:
            force: Force re-download even if file exists
            
        Returns:
            Path to downloaded file
        """
        output_path = self.data_dir / "ETTh1.csv"
        
        if output_path.exists() and not force:
            logger.info(f"ETTh1 already exists at {output_path}")
            return output_path
            
        logger.info("Downloading ETTh1 dataset...")
        url = self.DATASET_URLS["etth1"]
        urllib.request.urlretrieve(url, output_path)
        logger.info(f"Downloaded ETTh1 to {output_path}")
        
        return output_path
    
    def download_traffic(self, force: bool = False) -> Path:
        """
        Download Traffic dataset.
        Note: This dataset is large and may require alternative sources.
        
        Args:
            force: Force re-download even if file exists
            
        Returns:
            Path to downloaded file
        """
        output_path = self.data_dir / "traffic.csv"
        
        if output_path.exists() and not force:
            logger.info(f"Traffic already exists at {output_path}")
            return output_path
        
        # Traffic dataset handling
        # Option 1: Use GluonTS to download
        # Option 2: Manual download from UCI
        logger.warning("Traffic dataset requires manual download or GluonTS.")
        logger.info("See: https://archive.ics.uci.edu/dataset/204/pems+sf")
        
        # Placeholder - implement actual download logic
        raise NotImplementedError(
            "Traffic dataset download not implemented. "
            "Please download manually from UCI repository."
        )
    
    def download_weather(self, force: bool = False) -> Path:
        """
        Download Weather dataset.
        
        Args:
            force: Force re-download even if file exists
            
        Returns:
            Path to downloaded file
        """
        output_path = self.data_dir / "weather.csv"
        
        if output_path.exists() and not force:
            logger.info(f"Weather already exists at {output_path}")
            return output_path
        
        logger.warning("Weather dataset requires special handling.")
        logger.info("Consider using datasets from Informer paper repository.")
        
        # TODO: Implement weather download
        raise NotImplementedError(
            "Weather dataset download not implemented. "
            "Consider using alternative sources."
        )
    
    def download_exchange(self, force: bool = False) -> Path:
        """
        Download Exchange rate dataset.
        
        Args:
            force: Force re-download even if file exists
            
        Returns:
            Path to downloaded file
        """
        output_path = self.data_dir / "exchange_rate.csv"
        
        if output_path.exists() and not force:
            logger.info(f"Exchange already exists at {output_path}")
            return output_path
        
        # Exchange dataset from multivariate-time-series-data repo
        url = "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/exchange_rate/exchange_rate.txt"
        
        logger.info("Downloading Exchange rate dataset...")
        urllib.request.urlretrieve(url, output_path)
        logger.info(f"Downloaded Exchange to {output_path}")
        
        return output_path
    
    def download_all(self, force: bool = False) -> dict:
        """
        Download all datasets.
        
        Args:
            force: Force re-download
            
        Returns:
            Dictionary of dataset names to paths
        """
        results = {}
        
        # ETTh1
        try:
            results["etth1"] = self.download_etth1(force)
        except Exception as e:
            logger.error(f"Failed to download ETTh1: {e}")
            
        # Exchange
        try:
            results["exchange"] = self.download_exchange(force)
        except Exception as e:
            logger.error(f"Failed to download Exchange: {e}")
        
        # Log warnings for manual downloads
        logger.info("\n" + "="*50)
        logger.info("Some datasets require manual download:")
        logger.info("- Traffic: UCI PEMS-SF dataset")
        logger.info("- Weather: Max Planck Institute weather data")
        logger.info("="*50 + "\n")
        
        return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    downloader = DatasetDownloader()
    downloader.download_all()
