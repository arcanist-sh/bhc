-- Derived Eq, Ord, Enum and Bounded of a type from another module: `==`
-- compared addresses (False for equal values with fields) and enumerating
-- an imported enumeration never ended.
import F
import Data.Word (Word64)

main :: IO ()
main = do
  print (fp0 == FP 0 0, FP 1 2 == FP 1 2, FP 1 2 < FP 1 3)
  print (P2 1 2 == P2 1 2, P2 1 2 /= P2 1 3)
  print ([minBound .. maxBound :: E], fromEnum (maxBound :: E), succ E1)
