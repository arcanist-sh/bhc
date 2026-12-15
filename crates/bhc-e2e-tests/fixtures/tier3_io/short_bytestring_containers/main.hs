-- Data.ByteString.Short (a ShortByteString is a strict ByteString at run
-- time), the containers' fromDistinctAscList/toAscList, a kind signature
-- in a type, and the unchecked shifts.
{-# LANGUAGE KindSignatures #-}
import Data.Bits (unsafeShiftL, unsafeShiftR)
import qualified Data.ByteString.Char8 as BC
import qualified Data.ByteString.Short as SBS
import qualified Data.IntMap as IntMap
import qualified Data.IntSet as IntSet
import qualified Data.Map as Map
import qualified Data.Set as Set
import Data.Kind (Type)

newtype Wrap (f :: Type -> Type) a = Wrap (f a)

unwrap :: Wrap (Maybe :: Type -> Type) Int -> Maybe Int
unwrap (Wrap m) = m

main :: IO ()
main = do
  let s = SBS.toShort (BC.pack "short")
  print (SBS.length s, SBS.null s, SBS.unpack (SBS.pack [1, 2]), SBS.index s 0)
  print (SBS.fromShort s, SBS.null SBS.empty)
  print (Set.toList (Set.fromDistinctAscList [1, 2, 3 :: Int]))
  print (Map.toList (Map.fromDistinctAscList [(1 :: Int, "a"), (2, "b")]))
  print (IntMap.toList (IntMap.fromDistinctAscList [(1, True)]), IntSet.toAscList (IntSet.fromList [3, 1, 2]))
  print (unwrap (Wrap (Just 4)))
  print (unsafeShiftL (3 :: Int) 4, unsafeShiftR (-64 :: Int) 2)
