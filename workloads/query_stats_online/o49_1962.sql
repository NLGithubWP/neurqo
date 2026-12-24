SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2011-01-24 17:21:22'::timestamp AND p.PostTypeId=5;
