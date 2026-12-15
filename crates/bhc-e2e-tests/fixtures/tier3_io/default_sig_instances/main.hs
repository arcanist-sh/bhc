-- A class whose generic default has a default signature, at instances
-- that define the method: the default's constraints were demanded of them.
{-# LANGUAGE DefaultSignatures, FlexibleContexts #-}
import GHC.Generics

class GDescribe f where
  gdescribe :: f p -> String

instance GDescribe U1 where
  gdescribe _ = "U1"

instance GDescribe f => GDescribe (M1 i c f) where
  gdescribe (M1 x) = gdescribe x

class Describe a where
  describe :: a -> String
  default describe :: (Generic a, GDescribe (Rep a)) => a -> String
  describe = gdescribe . from

instance Describe Int where
  describe n = "int " ++ show n

instance Describe Bool where
  describe b = if b then "yes" else "no"

data Unit = Unit deriving Generic
instance Describe Unit

pair :: (Int, Bool) -> String
pair (n, b) = describe n ++ "/" ++ describe b

main :: IO ()
main = do
  putStrLn (pair (3, True))
  putStrLn (describe Unit)
