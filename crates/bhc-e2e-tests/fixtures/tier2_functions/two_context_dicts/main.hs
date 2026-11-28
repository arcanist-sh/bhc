{-# LANGUAGE KindSignatures, ScopedTypeVariables #-}
-- Two dictionaries of one class in an instance context, told apart by
-- scoped type annotations (binary's SumSize); one took the other's.
import Data.Word (Word64)

newtype Tagged (s :: * -> *) b = Tagged { unTagged :: b }

class SumSize f where
  sumSize :: Tagged f Word64

newtype C1 a p = C1 a
newtype D1 a p = D1 a
data Pair f g p = Pair (f p) (g p)

instance SumSize (C1 c) where
  sumSize = Tagged 1

instance SumSize (D1 c) where
  sumSize = Tagged 10

instance (SumSize a, SumSize b) => SumSize (Pair a b) where
  sumSize = Tagged (unTagged (sumSize :: Tagged a Word64) + 100 * unTagged (sumSize :: Tagged b Word64))

main :: IO ()
main = do
  print (unTagged (sumSize :: Tagged (Pair (C1 Int) (D1 Int)) Word64))
  print (unTagged (sumSize :: Tagged (Pair (D1 Int) (C1 Int)) Word64))
