module Path (Path (..), Seg (..), Name) where

import qualified Data.ByteString.Short as SBS

type Name = [Int]

newtype Path = Path {getPath :: SBS.ShortByteString}

data Seg = Seg Name Bool
