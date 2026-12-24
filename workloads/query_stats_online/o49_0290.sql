SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND u.CreationDate>='2012-12-22 15:26:46'::timestamp;
